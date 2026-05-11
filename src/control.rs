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
// 闭环控制与反馈
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use super::ops;

/// PID铁三角
pub fn pid_output(
    error: f64,
    integral: f64,
    derivative: f64,
    kp: f64,
    ki: f64,
    kd: f64,
) -> f64 {
    kp * error + ki * integral + kd * derivative
}

/// 无分支抗积分饱和，渐近线防爆
pub fn anti_windup(integral: f64, error: f64, dt: f64, limit: f64) -> f64 {
    let raw = integral + error * dt;
    ops::tanh_compress(raw, limit)
}

/// 连续磁滞防抖 (Bouc-Wen)，消灭继电器颤抖 [28]
pub fn hysteresis_update(val: f64, z_old: f64, band: f64, dt: f64) -> f64 {
    let safe_dt = dt.max(1e-10);
    let safe_band = band.max(EPSILON_MACHINE);
    let diff = val - z_old;
    let rate = diff / safe_dt;
    let clamped_rate = safe_band * (rate / safe_band).tanh();
    z_old + clamped_rate * safe_dt
}
