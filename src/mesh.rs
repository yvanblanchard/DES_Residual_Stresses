use ndarray::{Array1, Array2};
use std::collections::HashMap;
use std::fs;

use crate::quadrature::{shape_derivatives, jacobian_det, GAUSS_PTS_3D};
use crate::types::FeMesh;

/// Read Abaqus-format mesh files (CSV: node_id, x, y, z and element_id, n1..n8).
/// Remaps node IDs to 0-based sequential, sorts elements by z/y/x, computes volumes.
pub fn read_mesh(node_file: &str, element_file: &str) -> FeMesh {
    // Parse nodes
    let node_text = fs::read_to_string(node_file).expect("Cannot read node file");
    let mut raw_nodes: Vec<(usize, [f64; 3])> = Vec::new();
    for line in node_text.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 4 { continue; }
        let id: usize = match parts[0].parse() { Ok(v) => v, Err(_) => continue };
        let x: f64 = parts[1].parse().unwrap_or(0.0);
        let y: f64 = parts[2].parse().unwrap_or(0.0);
        let z: f64 = parts[3].parse().unwrap_or(0.0);
        raw_nodes.push((id, [x, y, z]));
    }
    raw_nodes.sort_by_key(|(id, _)| *id);

    // Build remap: old_id -> new_index (0-based)
    let mut id_map: HashMap<usize, usize> = HashMap::new();
    let n_nodes = raw_nodes.len();
    let mut nodes = Array2::<f64>::zeros((n_nodes, 3));
    for (new_idx, (old_id, coords)) in raw_nodes.iter().enumerate() {
        id_map.insert(*old_id, new_idx);
        nodes[[new_idx, 0]] = coords[0];
        nodes[[new_idx, 1]] = coords[1];
        nodes[[new_idx, 2]] = coords[2];
    }

    // Parse elements
    let elem_text = fs::read_to_string(element_file).expect("Cannot read element file");
    let mut raw_elements: Vec<[usize; 8]> = Vec::new();
    for line in elem_text.lines() {
        let line = line.trim();
        if line.is_empty() { continue; }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 9 { continue; }
        // parts[0] is element id (skip), parts[1..9] are node ids
        let mut el = [0usize; 8];
        let mut valid = true;
        for j in 0..8 {
            match parts[j + 1].parse::<usize>() {
                Ok(old_id) => {
                    el[j] = *id_map.get(&old_id).expect("Node ID not found in remap");
                }
                Err(_) => { valid = false; break; }
            }
        }
        if valid { raw_elements.push(el); }
    }

    // Sort elements by min z, then min y, then min x of their nodes
    raw_elements.sort_by(|a, b| {
        let min_z_a = a.iter().map(|&n| nodes[[n, 2]]).fold(f64::INFINITY, f64::min);
        let min_z_b = b.iter().map(|&n| nodes[[n, 2]]).fold(f64::INFINITY, f64::min);
        let cmp = min_z_a.partial_cmp(&min_z_b).unwrap();
        if cmp != std::cmp::Ordering::Equal { return cmp; }
        let min_y_a = a.iter().map(|&n| nodes[[n, 1]]).fold(f64::INFINITY, f64::min);
        let min_y_b = b.iter().map(|&n| nodes[[n, 1]]).fold(f64::INFINITY, f64::min);
        let cmp = min_y_a.partial_cmp(&min_y_b).unwrap();
        if cmp != std::cmp::Ordering::Equal { return cmp; }
        let min_x_a = a.iter().map(|&n| nodes[[n, 0]]).fold(f64::INFINITY, f64::min);
        let min_x_b = b.iter().map(|&n| nodes[[n, 0]]).fold(f64::INFINITY, f64::min);
        min_x_a.partial_cmp(&min_x_b).unwrap()
    });

    let n_els = raw_elements.len();
    let mut elements = Array2::<usize>::zeros((n_els, 8));
    for (i, el) in raw_elements.iter().enumerate() {
        for j in 0..8 {
            elements[[i, j]] = el[j];
        }
    }

    // Compute element volumes via 8-point Gauss quadrature
    let mut element_volumes = Array1::<f64>::zeros(n_els);
    for i in 0..n_els {
        let mut coords = [[0.0f64; 3]; 8];
        for j in 0..8 {
            let n = elements[[i, j]];
            coords[j] = [nodes[[n, 0]], nodes[[n, 1]], nodes[[n, 2]]];
        }
        let mut vol = 0.0;
        for gp in &GAUSS_PTS_3D {
            let dn = shape_derivatives(gp[0], gp[1], gp[2]);
            vol += jacobian_det(&dn, &coords);
        }
        element_volumes[i] = vol;
    }

    FeMesh { nodes, elements, element_volumes }
}

/// Classify elements into layers by average z-coordinate.
/// Returns a Vec of layer numbers (1-based, matching MATLAB).
pub fn find_elements_layer(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    bead_height: f64,
) -> Vec<usize> {
    let n_els = elements.nrows();

    // Find global min z across all nodes used by elements
    let mut min_z = f64::INFINITY;
    for i in 0..n_els {
        for j in 0..8 {
            let n = elements[[i, j]];
            let z = nodes[[n, 2]];
            if z < min_z { min_z = z; }
        }
    }

    let mut layers = vec![0usize; n_els];
    for i in 0..n_els {
        let mut z_avg = 0.0;
        for j in 0..8 {
            z_avg += nodes[[elements[[i, j]], 2]];
        }
        z_avg /= 8.0;
        layers[i] = ((z_avg - min_z) / bead_height).floor() as usize + 1;
    }
    layers
}
