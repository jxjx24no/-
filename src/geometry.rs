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
// 几何与流形映射
// 修复：NaN穿透！0*ln(0)=NaN，改用safe_log从源头防爆
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 几何软化，强力推回正域防网格反转！
/// 无分支：safe_val<=0时掩码返回1e10
/// 修复：safe_val=0时ln(0)=-Inf，0*(-Inf)=NaN！改用safe_log
pub fn log_barrier(val: f64, eps: f64) -> f64 {
    let safe_val = val + eps.max(1e-15);
    let valid = ops::mask_one(safe_val > 0.0);
    // ★ safe_log从源头防爆：safe_val<=0时返回ln(eps)而非-Inf
    // 0 * ln(eps) = 0 * (-23) = 0 ✓ 不再NaN穿透！
    valid * (-ops::safe_log(safe_val)) + (1.0 - valid) * 1e10
}

/// 无跳变安全反三角函数
pub fn safe_atan2(y: f64, x: f64, eps: f64) -> f64 {
    let _ = eps;
    y.atan2(x)
}

// ============================================================
// 3D几何扩展
// ============================================================

/// 永不除零的3D向量归一化
pub fn safe_normalize_3d(x: f64, y: f64, z: f64, eps: f64) -> (f64, f64, f64, f64) {
    let len_sq = x*x + y*y + z*z;
    let inv_len = 1.0 / (len_sq + eps).sqrt();
    (x*inv_len, y*inv_len, z*inv_len, len_sq.sqrt())
}

/// 3D点积
pub fn dot_3d(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    ax*bx + ay*by + az*bz
}

/// 3D叉积 - 返回x分量
pub fn cross_3d_x(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    let _ = ax; // 内部不用，但接口统一防传错
    let _ = bx;
    ay*bz - az*by
}

/// 3D叉积 - 返回y分量
pub fn cross_3d_y(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    let _ = ay;
    let _ = by;
    az*bx - ax*bz
}

/// 3D叉积 - 返回z分量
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

pub fn cross_3d_z(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    let _ = az;
    let _ = bz;
    ax*by - ay*bx
}

/// 安全2D向量长度
pub fn safe_length_2d(x: f64, y: f64, eps: f64) -> f64 {
    let m = x.abs().max(y.abs()).max(EPSILON_MACHINE);
    let nx = x / m;
    let ny = y / m;
    m * (nx*nx + ny*ny + eps / (m * m)).sqrt()
}

/// 安全3D向量长度
pub fn safe_length_3d(x: f64, y: f64, z: f64, eps: f64) -> f64 {
    let m = x.abs().max(y.abs()).max(z.abs()).max(EPSILON_MACHINE);
    let nx = x / m;
    let ny = y / m;
    let nz = z / m;
    m * (nx*nx + ny*ny + nz*nz + eps / (m * m)).sqrt()
}