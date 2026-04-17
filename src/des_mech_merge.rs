//! Mechanical-state projection across layer merges.
//!
//! When two stacked elements (one from layer l1, one from l2) are fused into
//! a single hex8 by `merge::merge_layers`, the per-IP stress and the element
//! orientation must travel with the geometry change. This module mirrors the
//! L2-projection pattern from `merge::compute_merged_temperatures`, but operates
//! on the 6-component Voigt stress tensor instead of a scalar temperature.
//!
//! Orientation is inherited from the lower (l1) parent: the bead direction is
//! frozen at deposition time, and the canonical layered build merges two
//! collinear beads — so picking the lower one is unambiguous and keeps the
//! merged-element local frame consistent with the residual stress already
//! present at the bottom IP layer.
//!
//! No projection of the nodal load vectors themselves is needed: F_th and F_σ
//! are re-assembled from the projected IP fields each step.

use ndarray::{Array2, Array3};
use std::collections::HashMap;

use crate::quadrature::{shape_functions, shape_derivatives, jacobian_det, GAUSS_PTS_3D};

/// σ and orientations on the post-merge mesh, ordered to match the element
/// layout produced by `merge::merge_layers`:
///   l1_remaining, l2_remaining, merged, other.
pub struct MechMergeResult {
    pub sigma_ip: Array3<f64>,     // (n_new_els, 8, 6) global Voigt
    pub orientations: Array2<f64>, // (n_new_els, 3) unit bead direction
}

/// Project σ_IP and orientations through the same layer merge that
/// `merge_layers` performs on the thermal mesh.
///
/// `old_*` describe the mesh BEFORE the merge; `new_*` describe the mesh
/// AFTER. We re-derive the upper/lower face pairing — the cost is negligible
/// next to the L2 projection — so this module stays independent of `merge.rs`.
///
/// Precondition: `new_nodes` / `new_elements` were produced by
/// `merge::merge_layers(old_nodes, old_elements, l1, l2, layer_ids, …)` with
/// the same arguments; otherwise the assembly order will not match.
pub fn merge_mech_state(
    old_nodes: &Array2<f64>,
    old_elements: &Array2<usize>,
    layer_ids: &[usize],
    l1: usize,
    l2: usize,
    sigma_ip_old: &Array3<f64>,
    orientations_old: &Array2<f64>,
    new_nodes: &Array2<f64>,
    new_elements: &Array2<usize>,
) -> MechMergeResult {
    let n_old = old_elements.nrows();

    let mut els_l1: Vec<(usize, [usize; 8])> = Vec::new();
    let mut els_l2: Vec<(usize, [usize; 8])> = Vec::new();
    let mut els_other: Vec<(usize, [usize; 8])> = Vec::new();
    for i in 0..n_old {
        let mut el = [0usize; 8];
        for j in 0..8 { el[j] = old_elements[[i, j]]; }
        if layer_ids[i] == l1 { els_l1.push((i, el)); }
        else if layer_ids[i] == l2 { els_l2.push((i, el)); }
        else { els_other.push((i, el)); }
    }

    let mut l1_upper_map: HashMap<[usize; 4], usize> = HashMap::new();
    for (idx, (_, el)) in els_l1.iter().enumerate() {
        let mut upper = [el[4], el[5], el[6], el[7]];
        upper.sort();
        l1_upper_map.insert(upper, idx);
    }

    let mut merged_pairs: Vec<(usize, usize)> = Vec::new();
    let mut l1_merged = vec![false; els_l1.len()];
    let mut l2_merged = vec![false; els_l2.len()];
    for (l2_idx, (_, el)) in els_l2.iter().enumerate() {
        let mut lower = [el[0], el[1], el[2], el[3]];
        lower.sort();
        if let Some(&l1_idx) = l1_upper_map.get(&lower) {
            merged_pairs.push((l1_idx, l2_idx));
            l1_merged[l1_idx] = true;
            l2_merged[l2_idx] = true;
        }
    }

    let merged_roots: Vec<(usize, usize)> = merged_pairs.iter()
        .map(|&(l1_idx, l2_idx)| (els_l1[l1_idx].0, els_l2[l2_idx].0))
        .collect();

    let l1_remaining: Vec<usize> = els_l1.iter().enumerate()
        .filter(|(i, _)| !l1_merged[*i]).map(|(_, (orig, _))| *orig).collect();
    let l2_remaining: Vec<usize> = els_l2.iter().enumerate()
        .filter(|(i, _)| !l2_merged[*i]).map(|(_, (orig, _))| *orig).collect();

    let pos1 = l1_remaining.len();
    let pos2 = pos1 + l2_remaining.len();
    let pos3 = pos2 + merged_roots.len();
    let total_els = new_elements.nrows();
    debug_assert_eq!(total_els, pos3 + els_other.len(),
        "new_elements row count does not match expected merge layout");

    let mut sigma_new = Array3::<f64>::zeros((total_els, 8, 6));
    let mut orient_new = Array2::<f64>::zeros((total_els, 3));

    for (i, &orig) in l1_remaining.iter().enumerate() {
        copy_state(orig, i, sigma_ip_old, orientations_old, &mut sigma_new, &mut orient_new);
    }
    for (i, &orig) in l2_remaining.iter().enumerate() {
        copy_state(orig, pos1 + i, sigma_ip_old, orientations_old, &mut sigma_new, &mut orient_new);
    }
    for (i, (orig, _)) in els_other.iter().enumerate() {
        copy_state(*orig, pos3 + i, sigma_ip_old, orientations_old, &mut sigma_new, &mut orient_new);
    }

    project_merged_sigma(
        old_nodes, old_elements, &merged_roots,
        new_nodes, new_elements,
        sigma_ip_old, pos2, &mut sigma_new,
    );

    for (i, &(root_l1, _)) in merged_roots.iter().enumerate() {
        for d in 0..3 {
            orient_new[[pos2 + i, d]] = orientations_old[[root_l1, d]];
        }
    }

    MechMergeResult { sigma_ip: sigma_new, orientations: orient_new }
}

#[inline]
fn copy_state(
    src: usize,
    dst: usize,
    sigma_old: &Array3<f64>,
    orient_old: &Array2<f64>,
    sigma_new: &mut Array3<f64>,
    orient_new: &mut Array2<f64>,
) {
    for ip in 0..8 {
        for c in 0..6 {
            sigma_new[[dst, ip, c]] = sigma_old[[src, ip, c]];
        }
    }
    for d in 0..3 {
        orient_new[[dst, d]] = orient_old[[src, d]];
    }
}

/// Mass-lumped L2 projection of σ from the 16 root IPs of every (root1, root2)
/// pair onto the merged element's 8 IPs, per Voigt component independently.
/// Mirrors `merge::compute_merged_temperatures` but with weight = N·dV — the
/// ρc factor used for the temperature projection cancels in the ratio and is
/// irrelevant for a tensor field with no associated conservation law.
fn project_merged_sigma(
    old_nodes: &Array2<f64>,
    old_elements: &Array2<usize>,
    merged_roots: &[(usize, usize)],
    new_nodes: &Array2<f64>,
    new_elements: &Array2<usize>,
    sigma_old: &Array3<f64>,
    pos2: usize,
    sigma_new: &mut Array3<f64>,
) {
    let n_merged = merged_roots.len();
    if n_merged == 0 { return; }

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
    let mut nodal_val = vec![[0.0f64; 6]; n_local_nodes];
    let mut nodal_w = vec![0.0f64; n_local_nodes];

    for (mi, &(root1, root2)) in merged_roots.iter().enumerate() {
        let merged_el_global: Vec<usize> = (0..8).map(|j| new_elements[[pos2 + mi, j]]).collect();
        let merged_el_local: Vec<usize> = merged_el_global.iter().map(|n| local_remap[n]).collect();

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

        for &root in &[root1, root2] {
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
                let xg = rmin[0] + (rmax[0] - rmin[0]) * (gp[0] + 1.0) / 2.0;
                let yg = rmin[1] + (rmax[1] - rmin[1]) * (gp[1] + 1.0) / 2.0;
                let zg = rmin[2] + (rmax[2] - rmin[2]) * (gp[2] + 1.0) / 2.0;
                let xi = (xg - min_c[0]) / (max_c[0] - min_c[0]) * 2.0 - 1.0;
                let eta = (yg - min_c[1]) / (max_c[1] - min_c[1]) * 2.0 - 1.0;
                let phi = (zg - min_c[2]) / (max_c[2] - min_c[2]) * 2.0 - 1.0;

                let dn = shape_derivatives(gp[0], gp[1], gp[2]);
                let dv = jacobian_det(&dn, &root_coords);
                let n = shape_functions(xi, eta, phi);

                for i in 0..8 {
                    let li = merged_el_local[i];
                    let w = n[i] * dv;
                    nodal_w[li] += w;
                    for c in 0..6 {
                        nodal_val[li][c] += w * sigma_old[[root, gp_idx, c]];
                    }
                }
            }
        }
    }

    let mut nodal_sigma = vec![[0.0f64; 6]; n_local_nodes];
    for i in 0..n_local_nodes {
        if nodal_w[i] > 0.0 {
            for c in 0..6 {
                nodal_sigma[i][c] = nodal_val[i][c] / nodal_w[i];
            }
        }
    }

    for mi in 0..n_merged {
        let merged_el_global: Vec<usize> = (0..8).map(|j| new_elements[[pos2 + mi, j]]).collect();
        let merged_el_local: Vec<usize> = merged_el_global.iter().map(|n| local_remap[n]).collect();
        for (gp_idx, gp) in GAUSS_PTS_3D.iter().enumerate() {
            let n = shape_functions(gp[0], gp[1], gp[2]);
            let mut s = [0.0f64; 6];
            for i in 0..8 {
                let li = merged_el_local[i];
                for c in 0..6 {
                    s[c] += nodal_sigma[li][c] * n[i];
                }
            }
            for c in 0..6 {
                sigma_new[[pos2 + mi, gp_idx, c]] = s[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merge::merge_layers;
    use ndarray::{array, Array2, Array3};

    /// Two unit cubes stacked along z, sharing the z=1 face (8 shared nodes).
    /// l1 (lower, layer 0): nodes 0..8; l2 (upper, layer 1): nodes 4..12.
    fn two_layer_stack() -> (Array2<f64>, Array2<usize>, Vec<usize>) {
        let nodes = array![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
            [0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [1.0, 1.0, 2.0], [0.0, 1.0, 2.0],
        ];
        let elements = array![
            [0usize, 1, 2, 3, 4, 5, 6, 7],
            [4usize, 5, 6, 7, 8, 9, 10, 11],
        ];
        let layer_ids = vec![0usize, 1];
        (nodes, elements, layer_ids)
    }

    fn run_merge(
        nodes: &Array2<f64>,
        elements: &Array2<usize>,
        layer_ids: &[usize],
    ) -> (Array2<f64>, Array2<usize>) {
        let dummy_temps = Array2::<f64>::zeros((elements.nrows(), 8));
        let res = merge_layers(nodes, elements, 0, 1, layer_ids, &dummy_temps, 1.0, 1.0);
        (res.nodes, res.elements)
    }

    #[test]
    fn no_merge_pairs_preserves_state() {
        // Layers that don't share faces: just reordering, no projection.
        let nodes = array![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
            // Disjoint upper cube — shifted in x so no shared face.
            [10.0, 0.0, 1.0], [11.0, 0.0, 1.0], [11.0, 1.0, 1.0], [10.0, 1.0, 1.0],
            [10.0, 0.0, 2.0], [11.0, 0.0, 2.0], [11.0, 1.0, 2.0], [10.0, 1.0, 2.0],
        ];
        let elements = array![
            [0usize, 1, 2, 3, 4, 5, 6, 7],
            [8usize, 9, 10, 11, 12, 13, 14, 15],
        ];
        let layer_ids = vec![0usize, 1];
        let (new_nodes, new_elements) = run_merge(&nodes, &elements, &layer_ids);

        let mut sigma_old = Array3::<f64>::zeros((2, 8, 6));
        for ip in 0..8 {
            for c in 0..6 {
                sigma_old[[0, ip, c]] = (ip as f64 + 1.0) * 1e6 + (c as f64) * 1e5;
                sigma_old[[1, ip, c]] = -(ip as f64 + 1.0) * 1e6 + (c as f64) * 1e5;
            }
        }
        let orient_old = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

        let res = merge_mech_state(
            &nodes, &elements, &layer_ids, 0, 1,
            &sigma_old, &orient_old,
            &new_nodes, &new_elements,
        );
        assert_eq!(res.sigma_ip.shape(), &[2, 8, 6]);
        assert_eq!(res.orientations.shape(), &[2, 3]);

        // Output ordering: l1_remaining (1 elt), l2_remaining (1 elt) — original
        // (orig=0) at index 0, (orig=1) at index 1 since both are unmerged.
        for ip in 0..8 {
            for c in 0..6 {
                assert!((res.sigma_ip[[0, ip, c]] - sigma_old[[0, ip, c]]).abs() < 1e-9);
                assert!((res.sigma_ip[[1, ip, c]] - sigma_old[[1, ip, c]]).abs() < 1e-9);
            }
        }
        for d in 0..3 {
            assert_eq!(res.orientations[[0, d]], orient_old[[0, d]]);
            assert_eq!(res.orientations[[1, d]], orient_old[[1, d]]);
        }
    }

    #[test]
    fn merged_uniform_sigma_is_preserved() {
        // L2 projection must reproduce constants exactly: feeding the same σ
        // at every IP of both roots must yield that σ at every IP of the
        // merged element.
        let (nodes, elements, layer_ids) = two_layer_stack();
        let (new_nodes, new_elements) = run_merge(&nodes, &elements, &layer_ids);
        assert_eq!(new_elements.nrows(), 1, "two-cube stack should merge into one");

        let sigma_const = [3.0e6, -1.5e6, 2.0e6, 0.7e6, -0.4e6, 0.9e6];
        let mut sigma_old = Array3::<f64>::zeros((2, 8, 6));
        for k in 0..2 {
            for ip in 0..8 {
                for c in 0..6 { sigma_old[[k, ip, c]] = sigma_const[c]; }
            }
        }
        let orient_old = array![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];

        let res = merge_mech_state(
            &nodes, &elements, &layer_ids, 0, 1,
            &sigma_old, &orient_old,
            &new_nodes, &new_elements,
        );

        assert_eq!(res.sigma_ip.shape(), &[1, 8, 6]);
        for ip in 0..8 {
            for c in 0..6 {
                assert!((res.sigma_ip[[0, ip, c]] - sigma_const[c]).abs() < 1e-6,
                        "ip={} c={}: {} vs {}", ip, c,
                        res.sigma_ip[[0, ip, c]], sigma_const[c]);
            }
        }
    }

    #[test]
    fn merged_orientation_inherited_from_lower_parent() {
        let (nodes, elements, layer_ids) = two_layer_stack();
        let (new_nodes, new_elements) = run_merge(&nodes, &elements, &layer_ids);
        let sigma_old = Array3::<f64>::zeros((2, 8, 6));
        // Lower bead along x, upper bead along y — pick lower.
        let orient_old = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

        let res = merge_mech_state(
            &nodes, &elements, &layer_ids, 0, 1,
            &sigma_old, &orient_old,
            &new_nodes, &new_elements,
        );
        assert_eq!(res.orientations.shape(), &[1, 3]);
        assert_eq!(res.orientations[[0, 0]], 1.0);
        assert_eq!(res.orientations[[0, 1]], 0.0);
        assert_eq!(res.orientations[[0, 2]], 0.0);
    }

    #[test]
    fn merged_step_sigma_preserves_volumetric_average() {
        // A mass-lumped L2 projection preserves constants exactly but smears
        // higher-order content. Feeding a step field σ_lower=1e6 / σ_upper=3e6
        // we cannot expect the merged IPs to reproduce the step — but the
        // volumetric mean must equal the volume-weighted parent mean (= 2e6
        // since both root cubes have equal volume), and every IP must remain
        // within the original [1e6, 3e6] envelope (no overshoot from a
        // monotone projection of a monotone field).
        let (nodes, elements, layer_ids) = two_layer_stack();
        let (new_nodes, new_elements) = run_merge(&nodes, &elements, &layer_ids);

        let mut sigma_old = Array3::<f64>::zeros((2, 8, 6));
        for ip in 0..8 {
            sigma_old[[0, ip, 0]] = 1.0e6;
            sigma_old[[1, ip, 0]] = 3.0e6;
        }
        let orient_old = array![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];

        let res = merge_mech_state(
            &nodes, &elements, &layer_ids, 0, 1,
            &sigma_old, &orient_old,
            &new_nodes, &new_elements,
        );

        let mean: f64 = (0..8).map(|ip| res.sigma_ip[[0, ip, 0]]).sum::<f64>() / 8.0;
        assert!((mean - 2.0e6).abs() < 1.0e3,
                "mean σ_xx = {} (expected 2e6)", mean);
        for ip in 0..8 {
            let s = res.sigma_ip[[0, ip, 0]];
            assert!(s >= 1.0e6 - 1e-6 && s <= 3.0e6 + 1e-6,
                    "ip={}: σ_xx = {} outside [1e6, 3e6]", ip, s);
        }
    }

    #[test]
    fn output_shapes_match_new_mesh() {
        // A 2-element layer below + 1-element layer above + 1 disjoint "other"
        // layer element. Only one l1 element pairs with the l2 element; the
        // other l1 element is unmerged.
        let nodes = array![
            // l1 lower face (z=0)
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0], [2.0, 1.0, 0.0],
            // l1 upper face = l2 lower face (z=1)
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
            [2.0, 0.0, 1.0], [2.0, 1.0, 1.0],
            // l2 upper face (z=2) — only above the first l1 cube
            [0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [1.0, 1.0, 2.0], [0.0, 1.0, 2.0],
            // "other" element nodes (layer 5, far away)
            [10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [11.0, 1.0, 0.0], [10.0, 1.0, 0.0],
            [10.0, 0.0, 1.0], [11.0, 0.0, 1.0], [11.0, 1.0, 1.0], [10.0, 1.0, 1.0],
        ];
        let elements = array![
            [0usize, 1, 2, 3, 6, 7, 8, 9],          // l1 cube #0 (mergeable)
            [1usize, 4, 5, 2, 7, 10, 11, 8],        // l1 cube #1 (no upper)
            [6usize, 7, 8, 9, 12, 13, 14, 15],      // l2 cube (matches #0)
            [16usize, 17, 18, 19, 20, 21, 22, 23],  // other layer element
        ];
        let layer_ids = vec![0usize, 0, 1, 5];
        let (new_nodes, new_elements) = run_merge(&nodes, &elements, &layer_ids);

        let mut sigma_old = Array3::<f64>::zeros((4, 8, 6));
        for k in 0..4 { for ip in 0..8 { sigma_old[[k, ip, 0]] = (k as f64 + 1.0) * 1e6; } }
        let orient_old = array![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ];

        let res = merge_mech_state(
            &nodes, &elements, &layer_ids, 0, 1,
            &sigma_old, &orient_old,
            &new_nodes, &new_elements,
        );

        // Expected new_elements layout: l1_remaining (1) + l2_remaining (0) +
        // merged (1) + other (1) = 3 rows.
        assert_eq!(res.sigma_ip.shape()[0], new_elements.nrows());
        assert_eq!(res.orientations.shape()[0], new_elements.nrows());
        assert_eq!(res.sigma_ip.shape()[1], 8);
        assert_eq!(res.sigma_ip.shape()[2], 6);

        // l1_remaining[0] = original l1 cube #1 (orig idx 1), so sigma == 2e6
        // and orientation == [0,1,0]:
        for ip in 0..8 { assert_eq!(res.sigma_ip[[0, ip, 0]], 2.0e6); }
        assert_eq!(res.orientations[[0, 0]], 0.0);
        assert_eq!(res.orientations[[0, 1]], 1.0);

        // Merged element at pos2 = 1: lumped L2 projection of a step field
        // {1e6 lower, 3e6 upper} preserves the volumetric mean (2e6) and
        // bounds, but not the step. Orientation inherited from lower parent.
        let mean: f64 = (0..8).map(|ip| res.sigma_ip[[1, ip, 0]]).sum::<f64>() / 8.0;
        assert!((mean - 2.0e6).abs() < 1.0e3, "merged mean σ_xx = {}", mean);
        for ip in 0..8 {
            let s = res.sigma_ip[[1, ip, 0]];
            assert!(s >= 1.0e6 - 1e-6 && s <= 3.0e6 + 1e-6,
                    "merged ip={}: σ_xx = {}", ip, s);
        }
        assert_eq!(res.orientations[[1, 0]], 1.0);
        assert_eq!(res.orientations[[1, 1]], 0.0);

        // "Other" element at index 2 keeps its state.
        for ip in 0..8 { assert_eq!(res.sigma_ip[[2, ip, 0]], 4.0e6); }
        assert_eq!(res.orientations[[2, 2]], 1.0);
    }
}
