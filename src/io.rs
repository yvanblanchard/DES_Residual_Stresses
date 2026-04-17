use ndarray::{Array1, Array2, Array3};
use std::fs::File;
use std::io::Write;

/// Write results as VTK unstructured grid (legacy ASCII format).
/// Replaces the MATLAB .mat output with Paraview-readable VTK.
pub fn write_vtk(
    filename: &str,
    step_no: usize,
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    nodal_temperatures: &Array1<f64>,
) {
    let path = format!("{}{}.vtk", filename, step_no);
    let mut f = File::create(&path).expect("Cannot create VTK file");

    let n_nodes = nodes.nrows();
    let n_els = elements.nrows();

    writeln!(f, "# vtk DataFile Version 3.0").unwrap();
    writeln!(f, "Thermal FEA step {}", step_no).unwrap();
    writeln!(f, "ASCII").unwrap();
    writeln!(f, "DATASET UNSTRUCTURED_GRID").unwrap();

    // Points
    writeln!(f, "POINTS {} double", n_nodes).unwrap();
    for i in 0..n_nodes {
        writeln!(f, "{} {} {}", nodes[[i, 0]], nodes[[i, 1]], nodes[[i, 2]]).unwrap();
    }

    // Cells (hex8 = VTK type 12)
    writeln!(f, "CELLS {} {}", n_els, n_els * 9).unwrap();
    for i in 0..n_els {
        write!(f, "8").unwrap();
        for j in 0..8 {
            write!(f, " {}", elements[[i, j]]).unwrap();
        }
        writeln!(f).unwrap();
    }

    // Cell types
    writeln!(f, "CELL_TYPES {}", n_els).unwrap();
    for _ in 0..n_els {
        writeln!(f, "12").unwrap();
    }

    // Point data: temperature
    writeln!(f, "POINT_DATA {}", n_nodes).unwrap();
    writeln!(f, "SCALARS Temperature double 1").unwrap();
    writeln!(f, "LOOKUP_TABLE default").unwrap();
    for i in 0..n_nodes {
        writeln!(f, "{}", nodal_temperatures[i]).unwrap();
    }
}

/// Write a mechanical-state VTK: nodal displacement vector + per-element
/// IP-averaged Voigt stress tensor (CELL_DATA SYMMETRIC_TENSORS).
pub fn write_vtk_mech(
    filename: &str,
    step_no: usize,
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    nodal_disp: &Array1<f64>,
    sigma_ip: &Array3<f64>,
) {
    let path = format!("{}{}.vtk", filename, step_no);
    let mut f = File::create(&path).expect("Cannot create VTK file");

    let n_nodes = nodes.nrows();
    let n_els = elements.nrows();

    writeln!(f, "# vtk DataFile Version 3.0").unwrap();
    writeln!(f, "Mechanical FEA step {}", step_no).unwrap();
    writeln!(f, "ASCII").unwrap();
    writeln!(f, "DATASET UNSTRUCTURED_GRID").unwrap();

    writeln!(f, "POINTS {} double", n_nodes).unwrap();
    for i in 0..n_nodes {
        writeln!(f, "{} {} {}", nodes[[i, 0]], nodes[[i, 1]], nodes[[i, 2]]).unwrap();
    }

    writeln!(f, "CELLS {} {}", n_els, n_els * 9).unwrap();
    for i in 0..n_els {
        write!(f, "8").unwrap();
        for j in 0..8 { write!(f, " {}", elements[[i, j]]).unwrap(); }
        writeln!(f).unwrap();
    }
    writeln!(f, "CELL_TYPES {}", n_els).unwrap();
    for _ in 0..n_els { writeln!(f, "12").unwrap(); }

    // Point data: displacement vector
    writeln!(f, "POINT_DATA {}", n_nodes).unwrap();
    writeln!(f, "VECTORS Displacement double").unwrap();
    for i in 0..n_nodes {
        writeln!(f, "{} {} {}",
            nodal_disp[3 * i], nodal_disp[3 * i + 1], nodal_disp[3 * i + 2]
        ).unwrap();
    }

    // Cell data: IP-averaged Voigt stress as a 3x3 symmetric tensor.
    // Voigt order [σ11, σ22, σ33, σ23, σ31, σ12] → matrix
    //   | σ11 σ12 σ31 |
    //   | σ12 σ22 σ23 |
    //   | σ31 σ23 σ33 |
    writeln!(f, "CELL_DATA {}", n_els).unwrap();
    writeln!(f, "TENSORS Stress double").unwrap();
    for k in 0..n_els {
        let mut s = [0.0f64; 6];
        for ip in 0..8 {
            for c in 0..6 { s[c] += sigma_ip[[k, ip, c]]; }
        }
        for c in 0..6 { s[c] /= 8.0; }
        writeln!(f, "{} {} {}", s[0], s[5], s[4]).unwrap();
        writeln!(f, "{} {} {}", s[5], s[1], s[3]).unwrap();
        writeln!(f, "{} {} {}", s[4], s[3], s[2]).unwrap();
        writeln!(f).unwrap();
    }
}
