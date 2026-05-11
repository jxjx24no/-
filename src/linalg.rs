// Copyright 2026 Jin Xian Hong
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// ============================================================
// 线性代数 — 2x2/3x3矩阵运算
// 全部用 mask_one / safe_inv / safe_sqrt 消灭 if 分支
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 2x2矩阵行列式
pub fn det2x2(a: f64, b: f64, c: f64, d: f64) -> f64 { a * d - b * c }

/// 3x3矩阵行列式
pub fn det3x3(
    a00: f64, a01: f64, a02: f64,
    a10: f64, a11: f64, a12: f64,
    a20: f64, a21: f64, a22: f64,
) -> f64 {
    a00 * (a11*a22 - a12*a21)
  - a01 * (a10*a22 - a12*a20)
  + a02 * (a10*a21 - a11*a20)
}

/// 2x2逆矩阵
/// 无分支：奇异时返回单位阵（用 safe_inv + 掩码切换）
pub fn inv2x2(a: f64, b: f64, c: f64, d: f64) -> [f64; 4] {
    let det = det2x2(a, b, c, d);
    let valid = ops::mask_one(det.abs() >= EPSILON_MACHINE);
    let inv_det = ops::safe_inv(det);
    let inv_result = [d*inv_det, -b*inv_det, -c*inv_det, a*inv_det];
    let identity = [1.0, 0.0, 0.0, 1.0];
    [
        valid * inv_result[0] + (1.0 - valid) * identity[0],
        valid * inv_result[1] + (1.0 - valid) * identity[1],
        valid * inv_result[2] + (1.0 - valid) * identity[2],
        valid * inv_result[3] + (1.0 - valid) * identity[3],
    ]
}

/// 3x3逆矩阵
/// 无分支：奇异时返回单位阵
pub fn inv3x3(m: &[f64; 9]) -> [f64; 9] {
    let det = det3x9(m);
    let valid = ops::mask_one(det.abs() >= EPSILON_MACHINE);
    let inv = ops::safe_inv(det);
    let c00 = m[4]*m[8] - m[5]*m[7];
    let c01 = -(m[3]*m[8] - m[5]*m[6]);
    let c02 = m[3]*m[7] - m[4]*m[6];
    let c10 = -(m[1]*m[8] - m[2]*m[7]);
    let c11 = m[0]*m[8] - m[2]*m[6];
    let c12 = -(m[0]*m[7] - m[1]*m[6]);
    let c20 = m[1]*m[5] - m[2]*m[4];
    let c21 = -(m[0]*m[5] - m[2]*m[3]);
    let c22 = m[0]*m[4] - m[1]*m[3];
    let inv_result = [
        c00*inv, c10*inv, c20*inv,
        c01*inv, c11*inv, c21*inv,
        c02*inv, c12*inv, c22*inv,
    ];
    let identity = [1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0];
    let mut result = [0.0; 9];
    for i in 0..9 {
        result[i] = valid * inv_result[i] + (1.0 - valid) * identity[i];
    }
    result
}

/// 3x3矩阵×3向量
pub fn mat3_vec3_mul(m: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0]*v[0] + m[1]*v[1] + m[2]*v[2],
        m[3]*v[0] + m[4]*v[1] + m[5]*v[2],
        m[6]*v[0] + m[7]*v[1] + m[8]*v[2],
    ]
}

/// 3x3矩阵乘法
pub fn mat3_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    [
        a[0]*b[0]+a[1]*b[3]+a[2]*b[6], a[0]*b[1]+a[1]*b[4]+a[2]*b[7], a[0]*b[2]+a[1]*b[5]+a[2]*b[8],
        a[3]*b[0]+a[4]*b[3]+a[5]*b[6], a[3]*b[1]+a[4]*b[4]+a[5]*b[7], a[3]*b[2]+a[4]*b[5]+a[5]*b[8],
        a[6]*b[0]+a[7]*b[3]+a[8]*b[6], a[6]*b[1]+a[7]*b[4]+a[8]*b[7], a[6]*b[2]+a[7]*b[5]+a[8]*b[8],
    ]
}

/// 3x3矩阵转置
pub fn mat3_transpose(m: &[f64; 9]) -> [f64; 9] {
    [m[0],m[3],m[6], m[1],m[4],m[7], m[2],m[5],m[8]]
}

/// 2x2实特征值
/// 无分支：复数特征值时掩码归零（用 safe_sqrt）
pub fn eigenvalues_2x2(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let tr = a + d;
    let det = a * d - b * c;
    let disc = tr * tr - 4.0 * det;
    let valid = ops::mask_one(disc >= 0.0);
    let sqrt_disc = ops::safe_sqrt(disc);
    (valid * 0.5 * (tr + sqrt_disc), valid * 0.5 * (tr - sqrt_disc))
}

/// 3D Gram-Schmidt正交化
pub fn gram_schmidt_3d(
    a: &[f64; 3], b: &[f64; 3], c: &[f64; 3], eps: f64,
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let na0 = (a[0]*a[0] + a[1]*a[1] + a[2]*a[2]).sqrt();
    let inv0 = 1.0 / (na0 + eps);
    let u0 = [a[0]*inv0, a[1]*inv0, a[2]*inv0];
    let dot_bu0 = b[0]*u0[0] + b[1]*u0[1] + b[2]*u0[2];
    let v1 = [b[0]-dot_bu0*u0[0], b[1]-dot_bu0*u0[1], b[2]-dot_bu0*u0[2]];
    let nv1 = (v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]).sqrt();
    let inv1 = 1.0 / (nv1 + eps);
    let u1 = [v1[0]*inv1, v1[1]*inv1, v1[2]*inv1];
    let dot_cu0 = c[0]*u0[0] + c[1]*u0[1] + c[2]*u0[2];
    let dot_cu1 = c[0]*u1[0] + c[1]*u1[1] + c[2]*u1[2];
    let v2 = [
        c[0] - dot_cu0*u0[0] - dot_cu1*u1[0],
        c[1] - dot_cu0*u0[1] - dot_cu1*u1[1],
        c[2] - dot_cu0*u0[2] - dot_cu1*u1[2],
    ];
    let nv2 = (v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2]).sqrt();
    let inv2 = 1.0 / (nv2 + eps);
    let u2 = [v2[0]*inv2, v2[1]*inv2, v2[2]*inv2];
    (u0, u1, u2)
}

fn det3x9(m: &[f64; 9]) -> f64 {
    det3x3(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8])
}
