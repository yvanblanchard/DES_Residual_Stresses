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

/// A material property as a piecewise-linear function of temperature.
///
/// - `temps` is sorted ascending, `vals[i]` is the property value at `temps[i]`.
/// - Single-point table = constant property (backward compatible).
/// - Values clamp at endpoints for temperatures outside the table range.
#[derive(Clone, Debug)]
pub struct PropertyTable {
    pub temps: Vec<f64>,
    pub vals: Vec<f64>,
}

impl PropertyTable {
    pub fn new_constant(val: f64) -> Self {
        Self { temps: vec![0.0], vals: vec![val] }
    }

    pub fn new(temps: Vec<f64>, vals: Vec<f64>) -> Self {
        assert_eq!(temps.len(), vals.len(), "temps and vals must have equal length");
        assert!(!temps.is_empty(), "property table must have at least one entry");
        Self { temps, vals }
    }

    pub fn eval(&self, t: f64) -> f64 {
        let n = self.temps.len();
        if n == 1 { return self.vals[0]; }
        if t <= self.temps[0] { return self.vals[0]; }
        if t >= self.temps[n - 1] { return self.vals[n - 1]; }
        let i = match self.temps.binary_search_by(|v| v.partial_cmp(&t).unwrap()) {
            Ok(i) => return self.vals[i],
            Err(i) => i,
        };
        let frac = (t - self.temps[i - 1]) / (self.temps[i] - self.temps[i - 1]);
        self.vals[i - 1] + frac * (self.vals[i] - self.vals[i - 1])
    }
}

/// Material properties evaluated at a single temperature point.
///
/// This is what `compliance()` / `stiffness()` / `thermal_strain_local()` receive.
/// Created by `MechParams::eval_at(T)`.
pub struct MechParamsScalar {
    pub e: [f64; 3],
    pub nu: [f64; 3],
    pub g: [f64; 3],
    pub alpha: [f64; 3],
    pub t_glass: f64,
}

/// Orthotropic mechanical parameters in the local (bead-aligned) frame,
/// with temperature-dependent properties.
///
/// Axes: 1 = bead deposition direction, 3 = build (global z),
/// 2 = 3 x 1. The 2-3 plane is treated as the plane of transverse isotropy
/// in Bhandari 2023, but the struct allows fully orthotropic input.
///
/// Poisson ratios are major: `nu[0] = nu12`, `nu[1] = nu23`, `nu[2] = nu31`.
/// Shear moduli ordering matches: `g[0] = G12`, `g[1] = G23`, `g[2] = G31`.
#[derive(Clone, Debug)]
pub struct MechParams {
    pub e: [PropertyTable; 3],
    pub nu: [PropertyTable; 3],
    pub g: [PropertyTable; 3],
    pub alpha: [PropertyTable; 3],
    pub t_glass: f64,
}

impl MechParams {
    pub fn eval_at(&self, t: f64) -> MechParamsScalar {
        MechParamsScalar {
            e: [self.e[0].eval(t), self.e[1].eval(t), self.e[2].eval(t)],
            nu: [self.nu[0].eval(t), self.nu[1].eval(t), self.nu[2].eval(t)],
            g: [self.g[0].eval(t), self.g[1].eval(t), self.g[2].eval(t)],
            alpha: [self.alpha[0].eval(t), self.alpha[1].eval(t), self.alpha[2].eval(t)],
            t_glass: self.t_glass,
        }
    }
}

impl Default for MechParams {
    /// CF-ABS values from Bhandari & Lopez-Anido 2023 (Tables IV and text).
    fn default() -> Self {
        Self {
            e: [PropertyTable::new_constant(4900.0e6),
                PropertyTable::new_constant(2500.0e6),
                PropertyTable::new_constant(2500.0e6)],
            nu: [PropertyTable::new_constant(0.18),
                 PropertyTable::new_constant(0.36),
                 PropertyTable::new_constant(0.36)],
            g: [PropertyTable::new_constant(900.0e6),
                PropertyTable::new_constant(900.0e6),
                PropertyTable::new_constant(900.0e6)],
            alpha: [PropertyTable::new_constant(25.0e-6),
                    PropertyTable::new_constant(40.0e-6),
                    PropertyTable::new_constant(80.0e-6)],
            t_glass: 373.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CrystParams {
    pub n: f64,
    pub k_table: PropertyTable,
    pub x_c_max: f64,
    pub shrinkage: [f64; 3],
    pub t_melt: f64,
}

#[derive(Clone, Debug)]
pub struct PronyBranch {
    pub g: f64,
    pub tau: f64,
}

#[derive(Clone, Debug)]
pub struct PronyParams {
    pub branches: Vec<PronyBranch>,
    pub t_ref: f64,
    pub c1: f64,
    pub c2: f64,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn property_table_constant() {
        let t = PropertyTable::new_constant(42.0);
        assert_eq!(t.eval(0.0), 42.0);
        assert_eq!(t.eval(1000.0), 42.0);
        assert_eq!(t.eval(-100.0), 42.0);
    }

    #[test]
    fn property_table_linear_interpolation() {
        let t = PropertyTable::new(vec![100.0, 200.0, 400.0], vec![10.0, 20.0, 60.0]);
        assert_eq!(t.eval(100.0), 10.0);
        assert_eq!(t.eval(200.0), 20.0);
        assert_eq!(t.eval(400.0), 60.0);
        assert!((t.eval(150.0) - 15.0).abs() < 1e-12);
        assert!((t.eval(300.0) - 40.0).abs() < 1e-12);
    }

    #[test]
    fn property_table_clamps_at_endpoints() {
        let t = PropertyTable::new(vec![200.0, 400.0], vec![10.0, 30.0]);
        assert_eq!(t.eval(100.0), 10.0);
        assert_eq!(t.eval(500.0), 30.0);
    }

    #[test]
    fn mech_params_default_eval_matches_constants() {
        let p = MechParams::default();
        let s = p.eval_at(300.0);
        assert_eq!(s.e[0], 4900.0e6);
        assert_eq!(s.e[1], 2500.0e6);
        assert_eq!(s.alpha[2], 80.0e-6);
        assert_eq!(s.t_glass, 373.0);
    }

    #[test]
    fn mech_params_temperature_dependent() {
        let p = MechParams {
            e: [PropertyTable::new(vec![300.0, 400.0], vec![5000.0e6, 4000.0e6]),
                PropertyTable::new(vec![300.0, 400.0], vec![2500.0e6, 500.0e6]),
                PropertyTable::new_constant(2500.0e6)],
            ..MechParams::default()
        };
        let s = p.eval_at(350.0);
        assert!((s.e[0] - 4500.0e6).abs() < 1e-3);
        assert!((s.e[1] - 1500.0e6).abs() < 1e-3);
        assert_eq!(s.e[2], 2500.0e6);
    }
}
