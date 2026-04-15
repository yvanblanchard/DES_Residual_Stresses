use ndarray::{Array2};
use kiddo::KdTree;
use std::fs;

/// Activation data: which elements activate at what time.
pub struct ActivationData {
    /// (element_index_0based, activation_time) sorted by time.
    pub entries: Vec<(usize, f64)>,
    /// Element centers (M x 3).
    pub centers: Array2<f64>,
    /// Deposition orientation per activated element.
    pub orientations: Array2<f64>,
}

/// Toolpath segment: start_time, start_xyz, end_xyz, duration, length.
struct Segment {
    time: f64,
    start: [f64; 3],
    end: [f64; 3],
    duration: f64,
    length: f64,
}

/// Calculate activation times for each element based on the deposition toolpath.
/// Translates calculate_activation_times.m.
pub fn calculate_activation_times(
    toolpath_file: &str,
    scale_factor: f64,
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    bead_width: f64,
    bead_thickness: f64,
) -> ActivationData {
    let n_els = elements.nrows();

    // Parse toolpath: each line is time, x, y, z, extrude_flag
    let text = fs::read_to_string(toolpath_file).expect("Cannot read toolpath file");
    let mut toolpath: Vec<[f64; 5]> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 5 { continue; }
        let vals: Vec<f64> = parts.iter().filter_map(|s| s.parse().ok()).collect();
        if vals.len() < 5 { continue; }
        toolpath.push([vals[0], vals[1] * scale_factor, vals[2] * scale_factor, vals[3] * scale_factor, vals[4]]);
    }

    // Compute element centers and layer numbers
    let mut centers = Array2::<f64>::zeros((n_els, 3));
    let mut layer_no = vec![0i64; n_els];
    for i in 0..n_els {
        let mut c = [0.0f64; 3];
        for j in 0..8 {
            let n = elements[[i, j]];
            c[0] += nodes[[n, 0]];
            c[1] += nodes[[n, 1]];
            c[2] += nodes[[n, 2]];
        }
        centers[[i, 0]] = c[0] / 8.0;
        centers[[i, 1]] = c[1] / 8.0;
        centers[[i, 2]] = c[2] / 8.0;
        layer_no[i] = ((centers[[i, 2]] - bead_thickness / 2.0) / bead_thickness).floor() as i64;
    }

    // Build segments where extrude_flag == 1
    let mut segments: Vec<Segment> = Vec::new();
    for i in 0..toolpath.len() - 1 {
        if toolpath[i][4] == 1.0 {
            let dx = toolpath[i + 1][1] - toolpath[i][1];
            let dy = toolpath[i + 1][2] - toolpath[i][2];
            let dz = toolpath[i + 1][3] - toolpath[i][3];
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            let dur = toolpath[i + 1][0] - toolpath[i][0];
            segments.push(Segment {
                time: toolpath[i][0],
                start: [toolpath[i][1], toolpath[i][2], toolpath[i][3]],
                end: [toolpath[i + 1][1], toolpath[i + 1][2], toolpath[i + 1][3]],
                duration: dur,
                length: len,
            });
        }
    }

    // Detect layer changes
    let mut layer_change = vec![false; segments.len()];
    for i in 1..segments.len() {
        if (segments[i - 1].start[2] - segments[i].start[2]).abs() > 1e-8 {
            layer_change[i] = true;
        }
    }

    // Activation search
    let mut is_activated = vec![false; n_els];
    let mut entries: Vec<(usize, f64)> = Vec::new();
    let mut orientations = Array2::<f64>::zeros((n_els, 3));

    let mut current_layer: i64 = 0;
    let search_radius = bead_width / 1.95;

    // Collect element indices per layer and build KD-tree
    let layer_els: Vec<usize> = (0..n_els).filter(|&i| layer_no[i] == current_layer).collect();
    let mut kdtree = build_kdtree_2d(&centers, &layer_els);
    let mut current_layer_els = layer_els;

    for (seg_idx, seg) in segments.iter().enumerate() {
        // Segment orientation
        let dx = seg.end[0] - seg.start[0];
        let dy = seg.end[1] - seg.start[1];
        let dz = seg.end[2] - seg.start[2];
        let mag = (dx * dx + dy * dy + dz * dz).sqrt();
        let orient = if mag > 1e-15 { [dx / mag, dy / mag, dz / mag] } else { [0.0, 0.0, 0.0] };

        if layer_change[seg_idx] {
            current_layer += 1;
            current_layer_els = (0..n_els).filter(|&i| layer_no[i] == current_layer).collect();
            kdtree = build_kdtree_2d(&centers, &current_layer_els);
        }

        // Subdivide segment into sample points
        let npts = ((seg.length / bead_width * 2.0).ceil() as usize).max(1) + 1;
        for p in 0..npts {
            let t_frac = p as f64 / (npts - 1).max(1) as f64;
            let px = seg.start[0] + t_frac * (seg.end[0] - seg.start[0]);
            let py = seg.start[1] + t_frac * (seg.end[1] - seg.start[1]);
            let pt_time = seg.time + t_frac * seg.duration;

            // Range search in 2D
            let neighbors = kdtree.within::<kiddo::SquaredEuclidean>(&[px, py], search_radius * search_radius);

            for neighbor in &neighbors {
                let local_idx = neighbor.item as usize;
                let global_idx = current_layer_els[local_idx];
                if !is_activated[global_idx] {
                    is_activated[global_idx] = true;
                    entries.push((global_idx, pt_time));
                    orientations[[global_idx, 0]] = orient[0];
                    orientations[[global_idx, 1]] = orient[1];
                    orientations[[global_idx, 2]] = orient[2];
                }
            }
        }
    }

    ActivationData { entries, centers, orientations }
}

fn build_kdtree_2d(centers: &Array2<f64>, indices: &[usize]) -> KdTree<f64, 2> {
    let mut tree = KdTree::new();
    for (local_idx, &global_idx) in indices.iter().enumerate() {
        tree.add(&[centers[[global_idx, 0]], centers[[global_idx, 1]]], local_idx as u64);
    }
    tree
}
