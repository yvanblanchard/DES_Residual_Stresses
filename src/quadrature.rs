/// Gauss quadrature points and hex8 shape functions.

const S: f64 = 0.5773502691896258; // 1/sqrt(3)

/// 8 Gauss points for 3D hex integration (xi, eta, zeta).
pub const GAUSS_PTS_3D: [[f64; 3]; 8] = [
    [-S, -S, -S],
    [ S, -S, -S],
    [ S,  S, -S],
    [-S,  S, -S],
    [-S, -S,  S],
    [ S, -S,  S],
    [ S,  S,  S],
    [-S,  S,  S],
];

/// 4 Gauss points for 2D quad integration (xi, eta).
pub const GAUSS_PTS_2D: [[f64; 2]; 4] = [
    [-S, -S],
    [ S, -S],
    [ S,  S],
    [-S,  S],
];

/// Trilinear hex8 shape functions evaluated at (x, y, z) in [-1,1]^3.
/// Returns N[0..8] in the same node ordering as MATLAB.
#[inline]
pub fn shape_functions(x: f64, y: f64, z: f64) -> [f64; 8] {
    let c = 0.125;
    [
        c * (1.0 - x) * (1.0 - y) * (1.0 - z),
        c * (1.0 + x) * (1.0 - y) * (1.0 - z),
        c * (1.0 + x) * (1.0 + y) * (1.0 - z),
        c * (1.0 - x) * (1.0 + y) * (1.0 - z),
        c * (1.0 - x) * (1.0 - y) * (1.0 + z),
        c * (1.0 + x) * (1.0 - y) * (1.0 + z),
        c * (1.0 + x) * (1.0 + y) * (1.0 + z),
        c * (1.0 - x) * (1.0 + y) * (1.0 + z),
    ]
}

/// Shape function derivatives dN/d(xi,eta,zeta): returns [3][8] = [[dN/dxi]; [dN/deta]; [dN/dzeta]].
/// Matches the MATLAB dN matrix exactly.
#[inline]
pub fn shape_derivatives(x: f64, y: f64, z: f64) -> [[f64; 8]; 3] {
    let c = 0.125;
    [
        // dN/dxi
        [
            c * (-(y - 1.0) * (z - 1.0)),
            c * ( (y - 1.0) * (z - 1.0)),
            c * (-(y + 1.0) * (z - 1.0)),
            c * ( (y + 1.0) * (z - 1.0)),
            c * ( (y - 1.0) * (z + 1.0)),
            c * (-(y - 1.0) * (z + 1.0)),
            c * ( (y + 1.0) * (z + 1.0)),
            c * (-(y + 1.0) * (z + 1.0)),
        ],
        // dN/deta
        [
            c * (-(x - 1.0) * (z - 1.0)),
            c * ( (x + 1.0) * (z - 1.0)),
            c * (-(x + 1.0) * (z - 1.0)),
            c * ( (x - 1.0) * (z - 1.0)),
            c * ( (x - 1.0) * (z + 1.0)),
            c * (-(x + 1.0) * (z + 1.0)),
            c * ( (x + 1.0) * (z + 1.0)),
            c * (-(x - 1.0) * (z + 1.0)),
        ],
        // dN/dzeta
        [
            c * (-(x - 1.0) * (y - 1.0)),
            c * ( (x + 1.0) * (y - 1.0)),
            c * (-(x + 1.0) * (y + 1.0)),
            c * ( (x - 1.0) * (y + 1.0)),
            c * ( (x - 1.0) * (y - 1.0)),
            c * (-(x + 1.0) * (y - 1.0)),
            c * ( (x + 1.0) * (y + 1.0)),
            c * (-(x - 1.0) * (y + 1.0)),
        ],
    ]
}

/// Bilinear quad4 shape functions for face integration at (xi, eta) in [-1,1]^2.
#[inline]
pub fn shape_functions_quad4(xi: f64, eta: f64) -> [f64; 4] {
    [
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    ]
}

/// Compute Jacobian matrix (3x3), its determinant, and B = J^-1 * dN (3x8).
/// `dn` is the shape derivatives [3][8], `coords` is the 8 node coordinates [8][3].
/// Returns (det_J, B[3][8]).
pub fn jacobian_and_b(dn: &[[f64; 8]; 3], coords: &[[f64; 3]; 8]) -> (f64, [[f64; 8]; 3]) {
    // J[i][j] = sum_k dN[i][k] * coords[k][j]
    let mut j_mat = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..8 {
                s += dn[i][k] * coords[k][j];
            }
            j_mat[i][j] = s;
        }
    }

    // det(J)
    let det = j_mat[0][0] * (j_mat[1][1] * j_mat[2][2] - j_mat[1][2] * j_mat[2][1])
            - j_mat[0][1] * (j_mat[1][0] * j_mat[2][2] - j_mat[1][2] * j_mat[2][0])
            + j_mat[0][2] * (j_mat[1][0] * j_mat[2][1] - j_mat[1][1] * j_mat[2][0]);

    // J^-1
    let inv_det = 1.0 / det;
    let mut j_inv = [[0.0f64; 3]; 3];
    j_inv[0][0] =  (j_mat[1][1] * j_mat[2][2] - j_mat[1][2] * j_mat[2][1]) * inv_det;
    j_inv[0][1] = -(j_mat[0][1] * j_mat[2][2] - j_mat[0][2] * j_mat[2][1]) * inv_det;
    j_inv[0][2] =  (j_mat[0][1] * j_mat[1][2] - j_mat[0][2] * j_mat[1][1]) * inv_det;
    j_inv[1][0] = -(j_mat[1][0] * j_mat[2][2] - j_mat[1][2] * j_mat[2][0]) * inv_det;
    j_inv[1][1] =  (j_mat[0][0] * j_mat[2][2] - j_mat[0][2] * j_mat[2][0]) * inv_det;
    j_inv[1][2] = -(j_mat[0][0] * j_mat[1][2] - j_mat[0][2] * j_mat[1][0]) * inv_det;
    j_inv[2][0] =  (j_mat[1][0] * j_mat[2][1] - j_mat[1][1] * j_mat[2][0]) * inv_det;
    j_inv[2][1] = -(j_mat[0][0] * j_mat[2][1] - j_mat[0][1] * j_mat[2][0]) * inv_det;
    j_inv[2][2] =  (j_mat[0][0] * j_mat[1][1] - j_mat[0][1] * j_mat[1][0]) * inv_det;

    // B = J^-1 * dN  (3x8)
    let mut b = [[0.0f64; 8]; 3];
    for i in 0..3 {
        for k in 0..8 {
            b[i][k] = j_inv[i][0] * dn[0][k] + j_inv[i][1] * dn[1][k] + j_inv[i][2] * dn[2][k];
        }
    }

    (det.abs(), b)
}

/// Compute only the Jacobian determinant (for volume computation).
pub fn jacobian_det(dn: &[[f64; 8]; 3], coords: &[[f64; 3]; 8]) -> f64 {
    let mut j_mat = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..8 {
                s += dn[i][k] * coords[k][j];
            }
            j_mat[i][j] = s;
        }
    }
    let det = j_mat[0][0] * (j_mat[1][1] * j_mat[2][2] - j_mat[1][2] * j_mat[2][1])
            - j_mat[0][1] * (j_mat[1][0] * j_mat[2][2] - j_mat[1][2] * j_mat[2][0])
            + j_mat[0][2] * (j_mat[1][0] * j_mat[2][1] - j_mat[1][1] * j_mat[2][0]);
    det.abs()
}
