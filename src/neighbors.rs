use ndarray::Array2;
use std::collections::HashMap;

use crate::types::HEX8_FACES;

/// Face neighbor data.
pub struct NeighborData {
    /// Whether face f of element k has a neighbor (n_els x 6).
    pub has_neighbor: Vec<[bool; 6]>,
    /// Neighbor element index for each face (n_els x 6), 0 if none.
    pub neighbor_id: Vec<[usize; 6]>,
    /// Face areas (n_els x 6).
    pub face_areas: Vec<[f64; 6]>,
    /// Distance between element centers for shared faces.
    pub neighbor_dist: Vec<[f64; 6]>,
}

/// Find face neighbors and compute face areas for hex8 elements.
/// Translates generate_neighbors2.m.
pub fn generate_neighbors(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    centers: &Array2<f64>,
) -> NeighborData {
    let n_els = elements.nrows();

    // Build face -> elements map
    // Key: sorted 4 node indices, Value: list of (element_idx, local_face_idx)
    let mut face_map: HashMap<[usize; 4], Vec<(usize, usize)>> = HashMap::new();

    for k in 0..n_els {
        for f in 0..6 {
            let mut face_nodes = [0usize; 4];
            for i in 0..4 {
                face_nodes[i] = elements[[k, HEX8_FACES[f][i]]];
            }
            face_nodes.sort();
            face_map.entry(face_nodes).or_default().push((k, f));
        }
    }

    let mut has_neighbor = vec![[false; 6]; n_els];
    let mut neighbor_id = vec![[0usize; 6]; n_els];
    let mut face_areas_out = vec![[0.0f64; 6]; n_els];
    let mut neighbor_dist = vec![[0.0f64; 6]; n_els];

    for (face_key, elems) in &face_map {
        // Compute face area
        let pts: Vec<[f64; 3]> = face_key.iter().map(|&n| {
            [nodes[[n, 0]], nodes[[n, 1]], nodes[[n, 2]]]
        }).collect();
        let area = quad_area_cross(&pts);

        if elems.len() == 2 {
            let (e1, f1) = elems[0];
            let (e2, f2) = elems[1];
            has_neighbor[e1][f1] = true;
            has_neighbor[e2][f2] = true;
            neighbor_id[e1][f1] = e2;
            neighbor_id[e2][f2] = e1;
            let dist = ((centers[[e1, 0]] - centers[[e2, 0]]).powi(2)
                      + (centers[[e1, 1]] - centers[[e2, 1]]).powi(2)
                      + (centers[[e1, 2]] - centers[[e2, 2]]).powi(2)).sqrt();
            neighbor_dist[e1][f1] = dist;
            neighbor_dist[e2][f2] = dist;
            face_areas_out[e1][f1] = area;
            face_areas_out[e2][f2] = area;
        } else if elems.len() == 1 {
            let (e, f) = elems[0];
            face_areas_out[e][f] = area;
        }
    }

    NeighborData { has_neighbor, neighbor_id, face_areas: face_areas_out, neighbor_dist }
}

fn quad_area_cross(pts: &[[f64; 3]]) -> f64 {
    // Using Newell's method for polygon area
    let n = pts.len();
    let mut normal = [0.0f64; 3];
    for i in 0..n {
        let j = (i + 1) % n;
        normal[0] += (pts[i][1] - pts[j][1]) * (pts[i][2] + pts[j][2]);
        normal[1] += (pts[i][2] - pts[j][2]) * (pts[i][0] + pts[j][0]);
        normal[2] += (pts[i][0] - pts[j][0]) * (pts[i][1] + pts[j][1]);
    }
    0.5 * (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt()
}
