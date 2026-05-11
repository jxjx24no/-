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
// 拓扑投影与降维
// 修复：缺失EPSILON_MACHINE导入
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops; 

/// 高斯衰减权重
/// 无分支版：用掩码替代if sigma_sq<=0
pub fn gaussian_weight(dist_sq: f64, sigma_sq: f64) -> f64 {
    let valid = (sigma_sq > 0.0) as i32 as f64;
    valid * ops::safe_exp(-dist_sq.max(0.0) / sigma_sq.max(EPSILON_MACHINE))
}

/// 降维投影：2D到1D
pub fn project_2d_to_1d(x: f64, y: f64, angle: f64) -> f64 {
    x * angle.cos() + y * angle.sin()
}

/// 快速逆平方根 [27]
/// 无分支版：用掩码替代if x<=0
pub fn inv_sqrt(x: f64) -> f64 {
    let valid = (x > 0.0) as i32 as f64;
    valid / x.max(EPSILON_MACHINE).sqrt()
}
