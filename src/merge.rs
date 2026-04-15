use ndarray::Array2;
use std::collections::HashMap;

use crate::quadrature::{shape_functions, shape_derivatives, jacobian_det, GAUSS_PTS_3D};

/// Result of merging two layers.
pub struct MergeResult {
    pub nodes: Array2<f64>,
    pub elements: Array2<usize>,
    pub layer_ids: Vec<usize>,
    pub element_temperatures: Array2<f64>,
}

/// Merge two adjacent layers (l1 below, l2 above) by combining elements that share faces.
/// Preserves thermal energy via L2 projection.
/// Translates merge_layers3.m.
pub fn merge_layers(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    l1: usize,
    l2: usize,
    layer_ids: &[usize],
    element_temperatures: &Array2<f64>,
    density: f64,
    specific_heat: f64,
) -> MergeResult {
    let n_els = elements.nrows();

    // Track original indices
    let mut els_l1: Vec<(usize, [usize; 8])> = Vec::new();
    let mut els_l2: Vec<(usize, [usize; 8])> = Vec::new();
    let mut els_other: Vec<(usize, [usize; 8])> = Vec::new();

    for i in 0..n_els {
        let mut el = [0usize; 8];
        for j in 0..8 { el[j] = elements[[i, j]]; }
        if layer_ids[i] == l1 { els_l1.push((i, el)); }
        else if layer_ids[i] == l2 { els_l2.push((i, el)); }
        else { els_other.push((i, el)); }
    }

    // Build sorted upper-face (nodes 4..8) map for l1 -> index in els_l1
    let mut l1_upper_map: HashMap<[usize; 4], usize> = HashMap::new();
    for (idx, (_, el)) in els_l1.iter().enumerate() {
        let mut upper = [el[4], el[5], el[6], el[7]];
        upper.sort();
        l1_upper_map.insert(upper, idx);
    }

    // Match l2 lower face (nodes 0..4) with l1 upper face
    let mut merged_pairs: Vec<(usize, usize)> = Vec::new(); // (l1_local, l2_local)
    let mut l2_merged = vec![false; els_l2.len()];
    let mut l1_merged = vec![false; els_l1.len()];

    for (l2_idx, (_, el)) in els_l2.iter().enumerate() {
        let mut lower = [el[0], el[1], el[2], el[3]];
        lower.sort();
        if let Some(&l1_idx) = l1_upper_map.get(&lower) {
            merged_pairs.push((l1_idx, l2_idx));
            l1_merged[l1_idx] = true;
            l2_merged[l2_idx] = true;
        }
    }

    // Build merged element connectivity: bottom 4 from l1, top 4 from l2
    let mut merged_elements: Vec<[usize; 8]> = Vec::new();
    let mut merged_roots: Vec<(usize, usize)> = Vec::new(); // (orig_idx_l1, orig_idx_l2)
    for &(l1_idx, l2_idx) in &merged_pairs {
        let el1 = &els_l1[l1_idx].1;
        let el2 = &els_l2[l2_idx].1;
        merged_elements.push([el1[0], el1[1], el1[2], el1[3], el2[4], el2[5], el2[6], el2[7]]);
        merged_roots.push((els_l1[l1_idx].0, els_l2[l2_idx].0));
    }

    // Remaining (unmerged) elements
    let l1_remaining: Vec<(usize, [usize; 8])> = els_l1.iter().enumerate()
        .filter(|(i, _)| !l1_merged[*i]).map(|(_, v)| *v).collect();
    let l2_remaining: Vec<(usize, [usize; 8])> = els_l2.iter().enumerate()
        .filter(|(i, _)| !l2_merged[*i]).map(|(_, v)| *v).collect();

    // Assemble new element list: l1_remaining, l2_remaining, merged, other
    let pos1 = l1_remaining.len();
    let pos2 = pos1 + l2_remaining.len();
    let pos3 = pos2 + merged_elements.len();
    let total_els = pos3 + els_other.len();

    let mut all_elements_raw: Vec<[usize; 8]> = Vec::with_capacity(total_els);
    for (_, el) in &l1_remaining { all_elements_raw.push(*el); }
    for (_, el) in &l2_remaining { all_elements_raw.push(*el); }
    for el in &merged_elements { all_elements_raw.push(*el); }
    for (_, el) in &els_other { all_elements_raw.push(*el); }

    // Remap nodes: find unique node IDs used, create compact node set
    let mut used_nodes: Vec<usize> = all_elements_raw.iter().flat_map(|el| el.iter().copied()).collect();
    used_nodes.sort();
    used_nodes.dedup();

    let mut node_remap: HashMap<usize, usize> = HashMap::new();
    let n_new_nodes = used_nodes.len();
    let mut new_nodes = Array2::<f64>::zeros((n_new_nodes, 3));
    for (new_idx, &old_idx) in used_nodes.iter().enumerate() {
        node_remap.insert(old_idx, new_idx);
        new_nodes[[new_idx, 0]] = nodes[[old_idx, 0]];
        new_nodes[[new_idx, 1]] = nodes[[old_idx, 1]];
        new_nodes[[new_idx, 2]] = nodes[[old_idx, 2]];
    }

    let mut new_elements = Array2::<usize>::zeros((total_els, 8));
    for i in 0..total_els {
        for j in 0..8 {
            new_elements[[i, j]] = node_remap[&all_elements_raw[i][j]];
        }
    }

    // Layer IDs
    let mut new_layer_ids = vec![0usize; total_els];
    for i in 0..pos1 { new_layer_ids[i] = l1; }
    for i in pos1..pos2 { new_layer_ids[i] = l2; }
    for i in pos2..pos3 { new_layer_ids[i] = l2; }
    for (i, (orig, _)) in els_other.iter().enumerate() {
        new_layer_ids[pos3 + i] = layer_ids[*orig];
    }

    // Element temperatures
    let mut new_temps = Array2::<f64>::zeros((total_els, 8));

    // Copy remaining element temps directly
    for (i, (orig, _)) in l1_remaining.iter().enumerate() {
        for j in 0..8 { new_temps[[i, j]] = element_temperatures[[*orig, j]]; }
    }
    for (i, (orig, _)) in l2_remaining.iter().enumerate() {
        for j in 0..8 { new_temps[[pos1 + i, j]] = element_temperatures[[*orig, j]]; }
    }
    for (i, (orig, _)) in els_other.iter().enumerate() {
        for j in 0..8 { new_temps[[pos3 + i, j]] = element_temperatures[[*orig, j]]; }
    }

    // Compute merged element temperatures via energy-conserving projection
    compute_merged_temperatures(
        nodes, elements, &merged_roots, &new_nodes, &new_elements,
        element_temperatures, density, specific_heat, pos2, &mut new_temps,
    );

    MergeResult {
        nodes: new_nodes,
        elements: new_elements,
        layer_ids: new_layer_ids,
        element_temperatures: new_temps,
    }
}

fn compute_merged_temperatures(
    old_nodes: &Array2<f64>,
    old_elements: &Array2<usize>,
    merged_roots: &[(usize, usize)],
    new_nodes: &Array2<f64>,
    new_elements: &Array2<usize>,
    old_temps: &Array2<f64>,
    density: f64,
    specific_heat: f64,
    pos2: usize,
    new_temps: &mut Array2<f64>,
) {
    let n_merged = merged_roots.len();
    if n_merged == 0 { return; }

    // For each merged element, collect 16 integration points (8 from each root)
    // and project via L2 to the merged element's 8 Gauss points.

    // Build local node set for merged elements
    let mut merged_node_set: Vec<usize> = Vec::new();
    for i in 0..n_merged {
        for j in 0..8 {
            merged_node_set.push(new_elements[[pos2 + i, j]]);
        }
    }
    merged_node_set.sort();
    merged_node_set.dedup();

    let mut local_remap: HashMap<usize, usize> = HashMap::new();
    for (li, &ni) in merged_node_set.iter().enumerate() {
        local_remap.insert(ni, li);
    }

    let n_local_nodes = merged_node_set.len();
    let mut nodal_heat = vec![0.0f64; n_local_nodes];
    let mut nodal_cap = vec![0.0f64; n_local_nodes];

    for (mi, &(root1, root2)) in merged_roots.iter().enumerate() {
        let merged_el_global: Vec<usize> = (0..8).map(|j| new_elements[[pos2 + mi, j]]).collect();
        let merged_el_local: Vec<usize> = merged_el_global.iter().map(|n| local_remap[n]).collect();

        // Get merged element node coords (in new_nodes)
        let mut merged_coords = [[0.0f64; 3]; 8];
        for j in 0..8 {
            let n = merged_el_global[j];
            merged_coords[j] = [new_nodes[[n, 0]], new_nodes[[n, 1]], new_nodes[[n, 2]]];
        }
        let min_c = merged_coords.iter().fold([f64::INFINITY; 3], |mut m, c| {
            for d in 0..3 { m[d] = m[d].min(c[d]); } m
        });
        let max_c = merged_coords.iter().fold([f64::NEG_INFINITY; 3], |mut m, c| {
            for d in 0..3 { m[d] = m[d].max(c[d]); } m
        });

        // Process root elements 1 and 2
        for (_root_idx, root) in [(0, root1), (1, root2)] {
            let mut root_coords = [[0.0f64; 3]; 8];
            for j in 0..8 {
                let n = old_elements[[root, j]];
                root_coords[j] = [old_nodes[[n, 0]], old_nodes[[n, 1]], old_nodes[[n, 2]]];
            }
            let rmin = root_coords.iter().fold([f64::INFINITY; 3], |mut m, c| {
                for d in 0..3 { m[d] = m[d].min(c[d]); } m
            });
            let rmax = root_coords.iter().fold([f64::NEG_INFINITY; 3], |mut m, c| {
                for d in 0..3 { m[d] = m[d].max(c[d]); } m
            });

            for (gp_idx, gp) in GAUSS_PTS_3D.iter().enumerate() {
                // Global coords of root integration point
                let xg = rmin[0] + (rmax[0] - rmin[0]) * (gp[0] + 1.0) / 2.0;
                let yg = rmin[1] + (rmax[1] - rmin[1]) * (gp[1] + 1.0) / 2.0;
                let zg = rmin[2] + (rmax[2] - rmin[2]) * (gp[2] + 1.0) / 2.0;

                // Map to merged element local coords
                let xi = (xg - min_c[0]) / (max_c[0] - min_c[0]) * 2.0 - 1.0;
                let eta = (yg - min_c[1]) / (max_c[1] - min_c[1]) * 2.0 - 1.0;
                let phi = (zg - min_c[2]) / (max_c[2] - min_c[2]) * 2.0 - 1.0;

                // dV from original element
                let dn = shape_derivatives(gp[0], gp[1], gp[2]);
                let dv = jacobian_det(&dn, &root_coords);

                let temp = old_temps[[root, gp_idx]];
                let n = shape_functions(xi, eta, phi);

                for i in 0..8 {
                    let li = merged_el_local[i];
                    let w = n[i] * density * specific_heat * dv;
                    nodal_heat[li] += w * temp;
                    nodal_cap[li] += w;
                }
            }
        }
    }

    // Compute nodal temperatures
    let mut merged_nodal_temp = vec![0.0f64; n_local_nodes];
    for i in 0..n_local_nodes {
        if nodal_cap[i] > 0.0 {
            merged_nodal_temp[i] = nodal_heat[i] / nodal_cap[i];
        }
    }

    // Interpolate back to integration points for each merged element
    for mi in 0..n_merged {
        let merged_el_global: Vec<usize> = (0..8).map(|j| new_elements[[pos2 + mi, j]]).collect();
        let merged_el_local: Vec<usize> = merged_el_global.iter().map(|n| local_remap[n]).collect();

        for (gp_idx, gp) in GAUSS_PTS_3D.iter().enumerate() {
            let n = shape_functions(gp[0], gp[1], gp[2]);
            let mut t = 0.0;
            for i in 0..8 {
                t += merged_nodal_temp[merged_el_local[i]] * n[i];
            }
            new_temps[[pos2 + mi, gp_idx]] = t;
        }
    }
}
