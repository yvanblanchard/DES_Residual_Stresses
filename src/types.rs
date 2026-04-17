use ndarray::{Array1, Array2};

/// Finite element mesh with hex8 elements.
pub struct FeMesh {
    /// Node coordinates (N x 3).
    pub nodes: Array2<f64>,
    /// Element connectivity, 0-based node indices (M x 8).
    pub elements: Array2<usize>,
    /// Element volumes (M).
    pub element_volumes: Array1<f64>,
}

/// Thermal material parameters.
pub struct ThermalParams {
    pub conductivity: f64,
    pub density: f64,
    pub specific_heat: f64,
    pub convection_coeff: f64,
    pub emissivity: f64,
    pub stefan_boltzmann: f64,
    pub extrusion_temp: f64,
    pub ambient_temp: f64,
}

impl Default for ThermalParams {
    fn default() -> Self {
        Self {
            conductivity: 0.2,
            density: 1100.0,
            specific_heat: 1200.0,
            convection_coeff: 4.0,
            emissivity: 0.9,
            stefan_boltzmann: 5.67e-8,
            extrusion_temp: 240.0 + 273.15,
            ambient_temp: 25.0 + 273.15,
        }
    }
}

/// Orthotropic mechanical parameters in the local (bead-aligned) frame.
///
/// Axes: 1 = bead deposition direction, 3 = build (global z),
/// 2 = 3 x 1. The 2-3 plane is treated as the plane of transverse isotropy
/// in Bhandari 2023, but the struct allows fully orthotropic input.
///
/// Poisson ratios are major: `nu[0] = nu12`, `nu[1] = nu23`, `nu[2] = nu31`.
/// Shear moduli ordering matches: `g[0] = G12`, `g[1] = G23`, `g[2] = G31`.
pub struct MechParams {
    pub e: [f64; 3],
    pub nu: [f64; 3],
    pub g: [f64; 3],
    pub alpha: [f64; 3],
    pub t_glass: f64,
}

impl Default for MechParams {
    /// CF-ABS values from Bhandari & Lopez-Anido 2023 (Tables IV and text).
    fn default() -> Self {
        Self {
            e: [4900.0e6, 2500.0e6, 2500.0e6],
            nu: [0.18, 0.36, 0.36],
            g: [900.0e6, 900.0e6, 900.0e6],
            alpha: [25.0e-6, 40.0e-6, 80.0e-6],
            t_glass: 373.0,
        }
    }
}

/// COO-format sparse matrix triples for assembly.
pub struct SparseTriples {
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
    pub shape: (usize, usize),
}

/// Hex8 face definitions: 6 faces, each defined by 4 local node indices (0-based).
/// Matches MATLAB: faces = [0 4 7 3; 1 2 6 5; 2 3 7 6; 0 1 5 4; 0 3 2 1; 4 5 6 7]
pub const HEX8_FACES: [[usize; 4]; 6] = [
    [0, 4, 7, 3],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [0, 1, 5, 4],
    [0, 3, 2, 1],
    [4, 5, 6, 7],
];
