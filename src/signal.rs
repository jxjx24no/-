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
// 信号滤波与防抖
// 全部用 mask_one 消灭 if 分支
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 计算一阶低通滤波系数
/// 无分支：tau<=0时直接返回1.0（无滤波）
pub fn lpf_alpha(dt: f64, tau: f64) -> f64 {
    let no_filter = ops::mask_one(tau <= 0.0);
    no_filter + (1.0 - no_filter) * (1.0 - (-dt.max(0.0) / tau.max(EPSILON_MACHINE)).exp())
}

/// 拒绝高频噪声，丝滑追踪稳态
pub fn low_pass_filter(y_old: f64, x_new: f64, alpha: f64) -> f64 {
    y_old + alpha * (x_new - y_old)
}

/// 临界阻尼追踪，极速且绝不超调！
/// 无分支：tau<=0时直接返回目标值
pub fn critical_damp(y_old: f64, x_target: f64, dt: f64, tau: f64) -> f64 {
    let no_filter = ops::mask_one(tau <= 0.0);
    let alpha = 1.0 - (-2.0 * dt.max(0.0) / tau.max(EPSILON_MACHINE)).exp();
    no_filter * x_target + (1.0 - no_filter) * (y_old + (x_target - y_old) * alpha)
}

/// 连续可导的绝对值替代品 [26]
pub fn pseudo_huber(error: f64, delta: f64) -> f64 {
    let safe_delta = delta.max(1e-10);
    let abs_err = error.abs();
    // m保证 >= safe_delta > 0，消灭除零；缩放防溢出
    let m = abs_err.max(safe_delta);
    let ne = abs_err / m;
    let nd = safe_delta / m;
    let len = m * (ne * ne + nd * nd).sqrt();
    // 数学严格等价于原公式，但绝不溢出
    len - safe_delta
}

// ============================================================
// 信号处理扩展
// ============================================================

/// Biquad IIR滤波器单步 (Direct Form I)
pub fn biquad_step(
    x_curr: f64, x_prev1: f64, x_prev2: f64,
    y_prev1: f64, y_prev2: f64,
    b0: f64, b1: f64, b2: f64, a1: f64, a2: f64,
) -> f64 {
    b0*x_curr + b1*x_prev1 + b2*x_prev2 - a1*y_prev1 - a2*y_prev2
}

/// 计算低通Biquad系数
pub fn biquad_lowpass_coeffs(fs: f64, fc: f64, q: f64) -> (f64, f64, f64, f64, f64) {
    let safe_fs = fs.max(EPSILON_MACHINE);
    let safe_fc = fc.max(EPSILON_MACHINE).min(safe_fs * 0.499);
    let safe_q = q.max(0.01);
    let w0 = std::f64::consts::TAU * safe_fc / safe_fs;
    let alpha = w0.sin() / (2.0 * safe_q);
    let cos_w0 = w0.cos();
    let b0 = (1.0 - cos_w0) / 2.0;
    let b1 = 1.0 - cos_w0;
    let b2 = (1.0 - cos_w0) / 2.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_w0;
    let a2 = 1.0 - alpha;
    (b0/a0, b1/a0, b2/a0, a1/a0, a2/a0)
}

/// 包络跟随器
pub fn envelope_follower(
    envelope: f64, input: f64,
    attack_time: f64, release_time: f64, dt: f64,
) -> f64 {
    let abs_input = input.abs();
    let diff = abs_input - envelope;
    let attack_alpha = lpf_alpha(dt, attack_time);
    let release_alpha = lpf_alpha(dt, release_time);
    let gate = 0.5 + 0.5 * (1000.0 * diff).tanh();
    let alpha = release_alpha + (attack_alpha - release_alpha) * gate;
    envelope + alpha * diff
}

/// Hann窗
pub fn hann_window(t: f64) -> f64 {
    0.5 * (1.0 - (std::f64::consts::TAU * t).cos())
}

/// Hamming窗
pub fn hamming_window(t: f64) -> f64 {
    0.54 - 0.46 * (std::f64::consts::TAU * t).cos()
}

/// Blackman窗
pub fn blackman_window(t: f64) -> f64 {
    0.42 - 0.5 * (std::f64::consts::TAU * t).cos()
         + 0.08 * (std::f64::consts::TAU * 2.0 * t).cos()
}
