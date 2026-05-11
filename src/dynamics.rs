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
// 物理动力学 — 弹簧/碰撞/积分/差分/梯度
// 全部用 mask_one 消灭 if 分支
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 阻尼弹簧单步 - 返回新位置
pub fn spring_damp_step_pos(
    pos: f64, vel: f64, target: f64, stiffness: f64, damping: f64, dt: f64,
) -> f64 {
    let safe_dt = dt.max(0.0);
    let safe_stiffness = stiffness.max(EPSILON_MACHINE);
    let safe_damping = damping.max(0.0);
    let displacement = pos - target;
    let force = -safe_stiffness * displacement - safe_damping * vel;
    let new_vel = vel + force * safe_dt;
    pos + new_vel * safe_dt
}

/// 阻尼弹簧单步 - 返回新速度
pub fn spring_damp_step_vel(
    pos: f64, vel: f64, target: f64, stiffness: f64, damping: f64, dt: f64,
) -> f64 {
    let safe_dt = dt.max(0.0);
    let safe_stiffness = stiffness.max(EPSILON_MACHINE);
    let safe_damping = damping.max(0.0);
    let displacement = pos - target;
    let force = -safe_stiffness * displacement - safe_damping * vel;
    vel + force * safe_dt
}

/// 1D碰撞 - 返回物体1的新速度
/// 无分支：total_mass<=0时掩码保持原速度
pub fn collision_1d_v1(v1: f64, m1: f64, v2: f64, m2: f64, restitution: f64) -> f64 {
    let total_mass = m1 + m2;
    let valid = ops::mask_one(total_mass > 0.0);
    let e = restitution.max(0.0).min(1.0);
    let result = ((m1 - e * m2) * v1 + (1.0 + e) * m2 * v2) / total_mass.max(EPSILON_MACHINE);
    valid * result + (1.0 - valid) * v1
}

/// 1D碰撞 - 返回物体2的新速度
pub fn collision_1d_v2(v1: f64, m1: f64, v2: f64, m2: f64, restitution: f64) -> f64 {
    let total_mass = m1 + m2;
    let valid = ops::mask_one(total_mass > 0.0);
    let e = restitution.max(0.0).min(1.0);
    let result = ((1.0 + e) * m1 * v1 + (m2 - e * m1) * v2) / total_mass.max(EPSILON_MACHINE);
    valid * result + (1.0 - valid) * v2
}

/// RK4组合器
pub fn rk4_combine(x: f64, k1: f64, k2: f64, k3: f64, k4: f64, dt: f64) -> f64 {
    x + dt / 6.0 * (k1 + 2.0*k2 + 2.0*k3 + k4)
}

/// 3D拉普拉斯中心差分
pub fn laplacian_3d(
    u_ijk: f64, u_ip: f64, u_im: f64, u_jp: f64, u_jm: f64, u_kp: f64, u_km: f64,
    dx: f64, dy: f64, dz: f64,
) -> f64 {
    let d2x = (u_ip - 2.0*u_ijk + u_im) / (dx*dx + EPSILON_MACHINE);
    let d2y = (u_jp - 2.0*u_ijk + u_jm) / (dy*dy + EPSILON_MACHINE);
    let d2z = (u_kp - 2.0*u_ijk + u_km) / (dz*dz + EPSILON_MACHINE);
    d2x + d2y + d2z
}

/// 中心差分法求导数
pub fn central_difference(f_plus: f64, f_minus: f64, h: f64) -> f64 {
    (f_plus - f_minus) / (2.0 * h + EPSILON_MACHINE)
}

/// 2D梯度幅值
pub fn gradient_magnitude_2d(df_dx: f64, df_dy: f64) -> f64 {
    (df_dx*df_dx + df_dy*df_dy).sqrt()
}
