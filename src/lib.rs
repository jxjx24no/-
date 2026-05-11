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

pub mod constitute;
pub mod ops;
pub mod thermo;
pub mod topo;
pub mod control;
pub mod signal;
pub mod geometry;
pub mod prob;
pub mod stochastic;
pub mod optim;
pub mod nn;
pub mod interp;
pub mod dynamics;
pub mod finance;
pub mod linalg;
pub mod fourier;
pub mod kalman;
pub mod stats;
pub mod conv;

use std::os::raw::{c_double, c_int};

// ============================================================
// 算子导出 — 无分支连续映射
// ============================================================

#[no_mangle]
pub extern "C" fn vn_smoothstep(t: c_double) -> c_double {
    ops::smoothstep(t) as c_double
}

#[no_mangle]
pub extern "C" fn vn_gaussian(d2: c_double, s2: c_double) -> c_double {
    topo::gaussian_weight(d2, s2) as c_double
}

#[no_mangle]
pub extern "C" fn vn_tanh_compress(x: c_double, a_max: c_double) -> c_double {
    ops::tanh_compress(x, a_max) as c_double
}

#[no_mangle]
pub extern "C" fn vn_softsign_compress(x: c_double, a_max: c_double) -> c_double {
    ops::softsign_compress(x, a_max) as c_double
}

#[no_mangle]
pub extern "C" fn vn_soft_clamp(x: c_double, lo: c_double, hi: c_double) -> c_double {
    ops::soft_clamp(x, lo, hi) as c_double
}

#[no_mangle]
pub extern "C" fn vn_phase_mix(
    x: c_double, threshold: c_double, sharpness: c_double,
) -> c_double {
    ops::phase_mix(x, threshold, sharpness) as c_double
}

#[no_mangle]
pub extern "C" fn vn_phase_blend(
    x: c_double, threshold: c_double, sharpness: c_double,
    val_below: c_double, val_above: c_double,
) -> c_double {
    ops::phase_blend(x, threshold, sharpness, val_below, val_above) as c_double
}

#[no_mangle]
pub extern "C" fn vn_positive_flux(x: c_double) -> c_double {
    ops::positive_flux(x) as c_double
}

#[no_mangle]
pub extern "C" fn vn_negative_flux(x: c_double) -> c_double {
    ops::negative_flux(x) as c_double
}

#[no_mangle]
pub extern "C" fn vn_quadratic_drag(v: c_double, k: c_double) -> c_double {
    ops::quadratic_drag(v, k) as c_double
}

#[no_mangle]
pub extern "C" fn vn_sigmoid(
    x: c_double, threshold: c_double, sharpness: c_double,
) -> c_double {
    ops::sigmoid(x, threshold, sharpness) as c_double
}

#[no_mangle]
pub extern "C" fn vn_inverse_smoothstep(x: c_double) -> c_double {
    ops::inverse_smoothstep(x) as c_double
}

#[no_mangle]
pub extern "C" fn vn_safe_div(a: c_double, b: c_double, eps: c_double) -> c_double {
    ops::safe_div(a, b, eps) as c_double
}

#[no_mangle]
pub extern "C" fn vn_smooth_deadzone(x: c_double, band: c_double) -> c_double {
    ops::smooth_deadzone(x, band) as c_double
}

#[no_mangle]
pub extern "C" fn vn_symplectic_euler_pos(
    pos: c_double, vel: c_double, force: c_double, dt: c_double, damping: c_double,
) -> c_double {
    let (new_pos, _) = ops::symplectic_euler(pos, vel, force, dt, damping);
    new_pos as c_double
}

#[no_mangle]
pub extern "C" fn vn_symplectic_euler_vel(
    pos: c_double, vel: c_double, force: c_double, dt: c_double, damping: c_double,
) -> c_double {
    let (_, new_vel) = ops::symplectic_euler(pos, vel, force, dt, damping);
    new_vel as c_double
}

#[no_mangle]
pub extern "C" fn vn_wiener_step(
    current: c_double, sigma: c_double, dt: c_double, rand_normal: c_double,
) -> c_double {
    ops::wiener_step(current, sigma, dt, rand_normal) as c_double
}

#[no_mangle]
pub extern "C" fn vn_lpf_alpha(dt: c_double, tau: c_double) -> c_double {
    signal::lpf_alpha(dt, tau) as c_double
}

#[no_mangle]
pub extern "C" fn vn_low_pass_filter(
    y_old: c_double, x_new: c_double, alpha: c_double,
) -> c_double {
    signal::low_pass_filter(y_old, x_new, alpha) as c_double
}

#[no_mangle]
pub extern "C" fn vn_critical_damp(
    y_old: c_double, x_target: c_double, dt: c_double, tau: c_double,
) -> c_double {
    signal::critical_damp(y_old, x_target, dt, tau) as c_double
}

#[no_mangle]
pub extern "C" fn vn_pseudo_huber(error: c_double, delta: c_double) -> c_double {
    signal::pseudo_huber(error, delta) as c_double
}

#[no_mangle]
pub extern "C" fn vn_pid_output(
    error: c_double, integral: c_double, derivative: c_double,
    kp: c_double, ki: c_double, kd: c_double,
) -> c_double {
    control::pid_output(error, integral, derivative, kp, ki, kd) as c_double
}

#[no_mangle]
pub extern "C" fn vn_anti_windup(
    integral: c_double, error: c_double, dt: c_double, limit: c_double,
) -> c_double {
    control::anti_windup(integral, error, dt, limit) as c_double
}

#[no_mangle]
pub extern "C" fn vn_hysteresis_update(
    val: c_double, z_old: c_double, band: c_double, dt: c_double,
) -> c_double {
    control::hysteresis_update(val, z_old, band, dt) as c_double
}

#[no_mangle]
pub extern "C" fn vn_boussinesq(
    g: c_double, alpha: c_double, t_local: c_double, t_ref: c_double,
) -> c_double {
    thermo::boussinesq_buoyancy(g, alpha, t_local, t_ref) as c_double
}

#[no_mangle]
pub extern "C" fn vn_variational_free_energy(
    pred_err: c_double, complexity: c_double,
) -> c_double {
    thermo::variational_free_energy(pred_err, complexity) as c_double
}

#[no_mangle]
pub extern "C" fn vn_ln_compress(raw: c_double) -> c_double {
    thermo::ln_compress(raw) as c_double
}

#[no_mangle]
pub extern "C" fn vn_inv_sqrt(x: c_double) -> c_double {
    topo::inv_sqrt(x) as c_double
}

#[no_mangle]
pub extern "C" fn vn_project_2d_to_1d(
    x: c_double, y: c_double, angle: c_double,
) -> c_double {
    topo::project_2d_to_1d(x, y, angle) as c_double
}

#[no_mangle]
pub extern "C" fn vn_log_barrier(val: c_double, eps: c_double) -> c_double {
    geometry::log_barrier(val, eps) as c_double
}

#[no_mangle]
pub extern "C" fn vn_safe_atan2(y: c_double, x: c_double, eps: c_double) -> c_double {
    geometry::safe_atan2(y, x, eps) as c_double
}

// ============================================================
// [linalg] 线性代数
// ============================================================
#[no_mangle]
pub extern "C" fn vn_det2x2(a: c_double, b: c_double, c: c_double, d: c_double) -> c_double {
    linalg::det2x2(a, b, c, d) as c_double
}
#[no_mangle]
pub extern "C" fn vn_det3x3(a00: c_double, a01: c_double, a02: c_double, a10: c_double, a11: c_double, a12: c_double, a20: c_double, a21: c_double, a22: c_double) -> c_double {
    linalg::det3x3(a00, a01, a02, a10, a11, a12, a20, a21, a22) as c_double
}
#[no_mangle]
pub extern "C" fn vn_eigenvalues_2x2_lambda1(a: c_double, b: c_double, c: c_double, d: c_double) -> c_double {
    let (l1, _) = linalg::eigenvalues_2x2(a, b, c, d); l1 as c_double
}
#[no_mangle]
pub extern "C" fn vn_eigenvalues_2x2_lambda2(a: c_double, b: c_double, c: c_double, d: c_double) -> c_double {
    let (_, l2) = linalg::eigenvalues_2x2(a, b, c, d); l2 as c_double
}

// ============================================================
// [fourier] 傅里叶变换
// ============================================================
#[no_mangle]
pub extern "C" fn vn_freq_resolution(sample_rate: c_double, n: i64) -> c_double {
    fourier::freq_resolution(sample_rate, n.max(1) as usize) as c_double
}
#[no_mangle]
pub extern "C" fn vn_freq_from_bin(bin: i64, sample_rate: c_double, n: i64) -> c_double {
    fourier::freq_from_bin(bin.max(0) as usize, sample_rate, n.max(1) as usize) as c_double
}

// ============================================================
// [kalman] 卡尔曼滤波
// ============================================================
#[no_mangle]
pub extern "C" fn vn_kalman_step_estimate(estimate: c_double, covariance: c_double, measurement: c_double, process_noise: c_double, measurement_noise: c_double) -> c_double {
    let state = kalman::KalmanState::new(estimate, covariance);
    let result = kalman::kalman_step(&state, measurement, process_noise, measurement_noise);
    result.estimate as c_double
}
#[no_mangle]
pub extern "C" fn vn_kalman_step_covariance(estimate: c_double, covariance: c_double, measurement: c_double, process_noise: c_double, measurement_noise: c_double) -> c_double {
    let state = kalman::KalmanState::new(estimate, covariance);
    let result = kalman::kalman_step(&state, measurement, process_noise, measurement_noise);
    result.error_covariance as c_double
}
#[no_mangle]
pub extern "C" fn vn_alpha_beta_step_pos(pos: c_double, vel: c_double, measurement: c_double, dt: c_double, alpha: c_double, beta: c_double) -> c_double {
    let (new_pos, _) = kalman::alpha_beta_step(pos, vel, measurement, dt, alpha, beta);
    new_pos as c_double
}
#[no_mangle]
pub extern "C" fn vn_alpha_beta_step_vel(pos: c_double, vel: c_double, measurement: c_double, dt: c_double, alpha: c_double, beta: c_double) -> c_double {
    let (_, new_vel) = kalman::alpha_beta_step(pos, vel, measurement, dt, alpha, beta);
    new_vel as c_double
}

// ============================================================
// [stats] 统计基础
// ============================================================
// ✅ 修复 1：vn_welford_mean
#[no_mangle] 
pub extern "C" fn vn_welford_mean(count: i64, old_mean: c_double, new_value: c_double) -> c_double {
    // 无分支防腐：负数提拉到0，再安全转 u64，杜绝 u64::MAX 穿透
    let safe_count = count.max(0) as u64;
    stats::welford_mean(safe_count, old_mean, new_value) as c_double
}
// ✅ 修复 2：vn_welford_m2_mean
#[no_mangle] 
pub extern "C" fn vn_welford_m2_mean(count: i64, old_mean: c_double, old_m2: c_double, new_value: c_double) -> c_double {
    let safe_count = count.max(0) as u64;
    let (new_mean, _) = stats::welford_m2(safe_count, old_mean, old_m2, new_value);
    new_mean as c_double
}
#[no_mangle] 
pub extern "C" fn vn_welford_m2_value(count: i64, old_mean: c_double, old_m2: c_double, new_value: c_double) -> c_double {
    let safe_count = count.max(0) as u64;
    let (_, new_m2) = stats::welford_m2(safe_count, old_mean, old_m2, new_value);
    new_m2 as c_double
}
#[no_mangle]
pub extern "C" fn vn_welford_variance(m2: c_double, count: i64) -> c_double {
    let count = if count < 0 { 0u64 } else { count as u64 }; // 拦截负数
    stats::welford_variance(m2, count) as c_double
}
#[no_mangle] 
pub extern "C" fn vn_welford_variance_pop(m2: c_double, count: i64) -> c_double {
    let safe_count = count.max(0) as u64;
    stats::welford_variance_pop(m2, safe_count) as c_double
}

// [31] 反停滞与热救援算子
#[no_mangle]
pub extern "C" fn vn_adaptive_sigma(
    variance: c_double, base_sigma: c_double,
    threshold: c_double, kick: c_double,
) -> c_double {
    ops::adaptive_sigma(variance, base_sigma, threshold, kick) as c_double
}

#[no_mangle]
pub extern "C" fn vn_annealing_temperature(
    step: i64, initial_temp: c_double, cooling_rate: c_double,
) -> c_double {
    ops::annealing_temperature(step, initial_temp, cooling_rate) as c_double
}

#[no_mangle]
pub extern "C" fn vn_stagnation_kick(
    variance: c_double, threshold: c_double,
    strength: c_double, rand_normal: c_double,
) -> c_double {
    ops::stagnation_kick(variance, threshold, strength, rand_normal) as c_double
}

// [32] 易错公式防护算子
#[no_mangle]
pub extern "C" fn vn_safe_dt_convection(c: c_double, dx: c_double) -> c_double {
    ops::safe_dt_convection(c, dx) as c_double
}

#[no_mangle]
pub extern "C" fn vn_safe_dt_diffusion(nu: c_double, dx: c_double) -> c_double {
    ops::safe_dt_diffusion(nu, dx) as c_double
}

#[no_mangle]
pub extern "C" fn vn_diffusion_1d(
    u_left: c_double, u_mid: c_double, u_right: c_double, dx: c_double,
) -> c_double {
    ops::diffusion_1d(u_left, u_mid, u_right, dx) as c_double
}

#[no_mangle]
pub extern "C" fn vn_laplacian_2d(
    u_ij: c_double, u_ip: c_double, u_im: c_double,
    u_jp: c_double, u_jm: c_double,
    dx: c_double, dy: c_double,
) -> c_double {
    ops::laplacian_2d(u_ij, u_ip, u_im, u_jp, u_jm, dx, dy) as c_double
}

#[no_mangle]
pub extern "C" fn vn_safe_inv(x: c_double) -> c_double {
    ops::safe_inv(x) as c_double
}

#[no_mangle]
pub extern "C" fn vn_safe_inv_sqrt(x: c_double) -> c_double {
    ops::safe_inv_sqrt(x) as c_double
}

#[no_mangle]
pub extern "C" fn vn_boussinesq_ydown(
    g: c_double, alpha: c_double, t_local: c_double, t_ref: c_double,
) -> c_double {
    ops::boussinesq_ydown(g, alpha, t_local, t_ref) as c_double
}

// [03] 安全三角与根号

#[no_mangle]
pub extern "C" fn vn_safe_acos(x: c_double) -> c_double {
    ops::safe_acos(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_asin(x: c_double) -> c_double {
    ops::safe_asin(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_sqrt(x: c_double) -> c_double {
    ops::safe_sqrt(x) as c_double
}

// [第一层] 数值安全 — 对数/幂/指数/正切族
#[no_mangle]
pub extern "C" fn vn_safe_log(x: c_double) -> c_double {
    ops::safe_log(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_log2(x: c_double) -> c_double {
    ops::safe_log2(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_log10(x: c_double) -> c_double {
    ops::safe_log10(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_pow(base: c_double, exp: c_double) -> c_double {
    ops::safe_pow(base, exp) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_exp(x: c_double) -> c_double {
    ops::safe_exp(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_tan(x: c_double) -> c_double {
    ops::safe_tan(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_nan_to_zero(x: c_double) -> c_double {
    ops::nan_to_zero(x) as c_double
}

// [第二层] 基础运算 — 硬限制
#[no_mangle]
pub extern "C" fn vn_clamp(x: c_double, lo: c_double, hi: c_double) -> c_double {
    ops::clamp(x, lo, hi) as c_double
}
#[no_mangle]
pub extern "C" fn vn_saturate(x: c_double) -> c_double {
    ops::saturate(x) as c_double
}

// [第三层] 插值 — 5次平滑
#[no_mangle]
pub extern "C" fn vn_smootherstep(t: c_double) -> c_double {
    ops::smootherstep(t) as c_double
}

// [04] 插值三件套
#[no_mangle]
pub extern "C" fn vn_lerp(a: c_double, b: c_double, t: c_double) -> c_double {
    ops::lerp(a, b, t) as c_double
}
#[no_mangle]
pub extern "C" fn vn_inverse_lerp(a: c_double, b: c_double, x: c_double) -> c_double {
    ops::inverse_lerp(a, b, x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_remap(
    x: c_double, lo_in: c_double, hi_in: c_double, lo_out: c_double, hi_out: c_double,
) -> c_double {
    ops::remap(x, lo_in, hi_in, lo_out, hi_out) as c_double
}

// [05] 角度工具
#[no_mangle]
pub extern "C" fn vn_wrap_angle(x: c_double) -> c_double {
    ops::wrap_angle(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_deg_to_rad(d: c_double) -> c_double {
    ops::deg_to_rad(d) as c_double
}
#[no_mangle]
pub extern "C" fn vn_rad_to_deg(r: c_double) -> c_double {
    ops::rad_to_deg(r) as c_double
}

// [06] 连续逻辑
#[no_mangle]
pub extern "C" fn vn_smooth_min(a: c_double, b: c_double, k: c_double) -> c_double {
    ops::smooth_min(a, b, k) as c_double
}
#[no_mangle]
pub extern "C" fn vn_smooth_max(a: c_double, b: c_double, k: c_double) -> c_double {
    ops::smooth_max(a, b, k) as c_double
}

// [07] 周期与取整
#[no_mangle]
pub extern "C" fn vn_fract(x: c_double) -> c_double {
    ops::fract(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_mod_positive(x: c_double, y: c_double) -> c_double {
    ops::mod_positive(x, y) as c_double
}

// [08] 浮点判等
#[no_mangle]
pub extern "C" fn vn_approx_eq(a: c_double, b: c_double, eps: c_double) -> c_int {
    if ops::approx_eq(a, b, eps) { 1 } else { 0 }
}
#[no_mangle]
pub extern "C" fn vn_is_finite(x: c_double) -> c_int {
    if ops::is_finite(x) { 1 } else { 0 }
}

// ============================================================
// [prob] 概率分布
// ============================================================
#[no_mangle]
pub extern "C" fn vn_erf(x: c_double) -> c_double {
    prob::erf(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_norm_pdf(x: c_double) -> c_double {
    prob::norm_pdf(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_norm_cdf(x: c_double) -> c_double {
    prob::norm_cdf(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_norm_inv(p: c_double) -> c_double {
    prob::norm_inv(p) as c_double
}

// ============================================================
// [stochastic] 随机过程
// ============================================================
#[no_mangle]
pub extern "C" fn vn_gbm_step(price: c_double, mu: c_double, sigma: c_double, dt: c_double, rand_normal: c_double) -> c_double {
    stochastic::gbm_step(price, mu, sigma, dt, rand_normal) as c_double
}
#[no_mangle]
pub extern "C" fn vn_ou_step(x: c_double, mu: c_double, theta: c_double, sigma: c_double, dt: c_double, rand_normal: c_double) -> c_double {
    stochastic::ou_step(x, mu, theta, sigma, dt, rand_normal) as c_double
}
#[no_mangle]
pub extern "C" fn vn_poisson_prob(k: c_double, lambda: c_double) -> c_double {
    stochastic::poisson_prob(k, lambda) as c_double
}
#[no_mangle]
pub extern "C" fn vn_exponential_cdf(x: c_double, lambda: c_double) -> c_double {
    stochastic::exponential_cdf(x, lambda) as c_double
}

// ============================================================
// [optim] 优化器
// ============================================================
#[no_mangle]
pub extern "C" fn vn_gradient_descent_step(x: c_double, gradient: c_double, lr: c_double) -> c_double {
    optim::gradient_descent_step(x, gradient, lr) as c_double
}
#[no_mangle]
pub extern "C" fn vn_momentum_step_x(x: c_double, velocity: c_double, gradient: c_double, lr: c_double, beta: c_double) -> c_double {
    optim::momentum_step_x(x, velocity, gradient, lr, beta) as c_double
}
#[no_mangle]
pub extern "C" fn vn_momentum_step_v(velocity: c_double, gradient: c_double, beta: c_double) -> c_double {
    optim::momentum_step_v(velocity, gradient, beta) as c_double
}
#[no_mangle]
pub extern "C" fn vn_adam_step_x(x: c_double, m: c_double, v: c_double, gradient: c_double, lr: c_double, beta1: c_double, beta2: c_double, step: i64, eps: c_double) -> c_double {
    optim::adam_step_x(x, m, v, gradient, lr, beta1, beta2, step, eps) as c_double
}
#[no_mangle]
pub extern "C" fn vn_adam_step_m(m: c_double, gradient: c_double, beta1: c_double) -> c_double {
    optim::adam_step_m(m, gradient, beta1) as c_double
}
#[no_mangle]
pub extern "C" fn vn_adam_step_v(v: c_double, gradient: c_double, beta2: c_double) -> c_double {
    optim::adam_step_v(v, gradient, beta2) as c_double
}
#[no_mangle]
pub extern "C" fn vn_rmsprop_step_x(x: c_double, v: c_double, gradient: c_double, lr: c_double, beta: c_double, eps: c_double) -> c_double {
    optim::rmsprop_step_x(x, v, gradient, lr, beta, eps) as c_double
}
#[no_mangle]
pub extern "C" fn vn_rmsprop_step_v(v: c_double, gradient: c_double, beta: c_double) -> c_double {
    optim::rmsprop_step_v(v, gradient, beta) as c_double
}

// ============================================================
// [nn] 神经网络原语
// ============================================================
#[no_mangle]
pub extern "C" fn vn_relu(x: c_double) -> c_double {
    nn::relu(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_leaky_relu(x: c_double, alpha: c_double) -> c_double {
    nn::leaky_relu(x, alpha) as c_double
}
#[no_mangle]
pub extern "C" fn vn_softplus(x: c_double) -> c_double {
    nn::softplus(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_gelu(x: c_double) -> c_double {
    nn::gelu(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_swish(x: c_double) -> c_double {
    nn::swish(x) as c_double
}
#[no_mangle]
pub extern "C" fn vn_binary_cross_entropy(prediction: c_double, target: c_double, eps: c_double) -> c_double {
    nn::binary_cross_entropy(prediction, target, eps) as c_double
}
#[no_mangle]
pub extern "C" fn vn_categorical_cross_entropy(prediction: c_double, target: c_double, eps: c_double) -> c_double {
    nn::categorical_cross_entropy(prediction, target, eps) as c_double
}
#[no_mangle]
pub extern "C" fn vn_cosine_similarity_2d(ax: c_double, ay: c_double, bx: c_double, by: c_double, eps: c_double) -> c_double {
    nn::cosine_similarity_2d(ax, ay, bx, by, eps) as c_double
}
#[no_mangle]
pub extern "C" fn vn_kl_divergence(p: c_double, q: c_double, eps: c_double) -> c_double {
    nn::kl_divergence(p, q, eps) as c_double
}

// ============================================================
// [interp] 高级插值
// ============================================================
#[no_mangle]
pub extern "C" fn vn_cubic_hermite(t: c_double, p0: c_double, p1: c_double, m0: c_double, m1: c_double) -> c_double {
    interp::cubic_hermite(t, p0, p1, m0, m1) as c_double
}
#[no_mangle]
pub extern "C" fn vn_catmull_rom(t: c_double, p_prev: c_double, p0: c_double, p1: c_double, p_next: c_double) -> c_double {
    interp::catmull_rom(t, p_prev, p0, p1, p_next) as c_double
}
#[no_mangle]
pub extern "C" fn vn_bezier_quadratic(t: c_double, p0: c_double, p1: c_double, p2: c_double) -> c_double {
    interp::bezier_quadratic(t, p0, p1, p2) as c_double
}
#[no_mangle]
pub extern "C" fn vn_bezier_cubic(t: c_double, p0: c_double, p1: c_double, p2: c_double, p3: c_double) -> c_double {
    interp::bezier_cubic(t, p0, p1, p2, p3) as c_double
}

// ============================================================
// [dynamics] 物理动力学
// ============================================================
#[no_mangle]
pub extern "C" fn vn_spring_damp_step_pos(pos: c_double, vel: c_double, target: c_double, stiffness: c_double, damping: c_double, dt: c_double) -> c_double {
    dynamics::spring_damp_step_pos(pos, vel, target, stiffness, damping, dt) as c_double
}
#[no_mangle]
pub extern "C" fn vn_spring_damp_step_vel(pos: c_double, vel: c_double, target: c_double, stiffness: c_double, damping: c_double, dt: c_double) -> c_double {
    dynamics::spring_damp_step_vel(pos, vel, target, stiffness, damping, dt) as c_double
}
#[no_mangle]
pub extern "C" fn vn_collision_1d_v1(v1: c_double, m1: c_double, v2: c_double, m2: c_double, restitution: c_double) -> c_double {
    dynamics::collision_1d_v1(v1, m1, v2, m2, restitution) as c_double
}
#[no_mangle]
pub extern "C" fn vn_collision_1d_v2(v1: c_double, m1: c_double, v2: c_double, m2: c_double, restitution: c_double) -> c_double {
    dynamics::collision_1d_v2(v1, m1, v2, m2, restitution) as c_double
}
#[no_mangle]
pub extern "C" fn vn_rk4_combine(x: c_double, k1: c_double, k2: c_double, k3: c_double, k4: c_double, dt: c_double) -> c_double {
    dynamics::rk4_combine(x, k1, k2, k3, k4, dt) as c_double
}
#[no_mangle]
pub extern "C" fn vn_laplacian_3d(u_ijk: c_double, u_ip: c_double, u_im: c_double, u_jp: c_double, u_jm: c_double, u_kp: c_double, u_km: c_double, dx: c_double, dy: c_double, dz: c_double) -> c_double {
    dynamics::laplacian_3d(u_ijk, u_ip, u_im, u_jp, u_jm, u_kp, u_km, dx, dy, dz) as c_double
}
#[no_mangle]
pub extern "C" fn vn_central_difference(f_plus: c_double, f_minus: c_double, h: c_double) -> c_double {
    dynamics::central_difference(f_plus, f_minus, h) as c_double
}
#[no_mangle]
pub extern "C" fn vn_gradient_magnitude_2d(df_dx: c_double, df_dy: c_double) -> c_double {
    dynamics::gradient_magnitude_2d(df_dx, df_dy) as c_double
}

// ============================================================
// [finance] 金融工程
// ============================================================
#[no_mangle]
pub extern "C" fn vn_log_return(p1: c_double, p2: c_double) -> c_double {
    finance::log_return(p1, p2) as c_double
}
#[no_mangle]
pub extern "C" fn vn_simple_return(p1: c_double, p2: c_double) -> c_double {
    finance::simple_return(p1, p2) as c_double
}
#[no_mangle]
pub extern "C" fn vn_sharpe_ratio(mean: c_double, std: c_double, risk_free: c_double) -> c_double {
    finance::sharpe_ratio(mean, std, risk_free) as c_double
}
#[no_mangle]
pub extern "C" fn vn_volatility_annualized(std: c_double, periods_per_year: c_double) -> c_double {
    finance::volatility_annualized(std, periods_per_year) as c_double
}
#[no_mangle]
pub extern "C" fn vn_black_scholes_call(s: c_double, k: c_double, r: c_double, t: c_double, sigma: c_double) -> c_double {
    finance::black_scholes_call(s, k, r, t, sigma) as c_double
}
#[no_mangle]
pub extern "C" fn vn_black_scholes_put(s: c_double, k: c_double, r: c_double, t: c_double, sigma: c_double) -> c_double {
    finance::black_scholes_put(s, k, r, t, sigma) as c_double
}

// ============================================================
// [signal] 信号处理扩展
// ============================================================
#[no_mangle]
pub extern "C" fn vn_biquad_step(x_curr: c_double, x_prev1: c_double, x_prev2: c_double, y_prev1: c_double, y_prev2: c_double, b0: c_double, b1: c_double, b2: c_double, a1: c_double, a2: c_double) -> c_double {
    signal::biquad_step(x_curr, x_prev1, x_prev2, y_prev1, y_prev2, b0, b1, b2, a1, a2) as c_double
}
#[no_mangle]
pub extern "C" fn vn_biquad_lowpass_b0(fs: c_double, fc: c_double, q: c_double) -> c_double {
    let (b0,_,_,_,_) = signal::biquad_lowpass_coeffs(fs, fc, q); b0 as c_double
}
#[no_mangle]
pub extern "C" fn vn_biquad_lowpass_b1(fs: c_double, fc: c_double, q: c_double) -> c_double {
    let (_,b1,_,_,_) = signal::biquad_lowpass_coeffs(fs, fc, q); b1 as c_double
}
#[no_mangle]
pub extern "C" fn vn_biquad_lowpass_b2(fs: c_double, fc: c_double, q: c_double) -> c_double {
    let (_,_,b2,_,_) = signal::biquad_lowpass_coeffs(fs, fc, q); b2 as c_double
}
#[no_mangle]
pub extern "C" fn vn_biquad_lowpass_a1(fs: c_double, fc: c_double, q: c_double) -> c_double {
    let (_,_,_,a1,_) = signal::biquad_lowpass_coeffs(fs, fc, q); a1 as c_double
}
#[no_mangle]
pub extern "C" fn vn_biquad_lowpass_a2(fs: c_double, fc: c_double, q: c_double) -> c_double {
    let (_,_,_,_,a2) = signal::biquad_lowpass_coeffs(fs, fc, q); a2 as c_double
}
#[no_mangle]
pub extern "C" fn vn_envelope_follower(envelope: c_double, input: c_double, attack_time: c_double, release_time: c_double, dt: c_double) -> c_double {
    signal::envelope_follower(envelope, input, attack_time, release_time, dt) as c_double
}
#[no_mangle]
pub extern "C" fn vn_hann_window(t: c_double) -> c_double {
    signal::hann_window(t) as c_double
}
#[no_mangle]
pub extern "C" fn vn_hamming_window(t: c_double) -> c_double {
    signal::hamming_window(t) as c_double
}
#[no_mangle]
pub extern "C" fn vn_blackman_window(t: c_double) -> c_double {
    signal::blackman_window(t) as c_double
}

// ============================================================
// [geometry] 3D几何扩展
// ============================================================
#[no_mangle]
pub extern "C" fn vn_safe_normalize_3d_x(x: c_double, y: c_double, z: c_double, eps: c_double) -> c_double {
    let (nx,_,_,_) = geometry::safe_normalize_3d(x, y, z, eps); nx as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_normalize_3d_y(x: c_double, y: c_double, z: c_double, eps: c_double) -> c_double {
    let (_,ny,_,_) = geometry::safe_normalize_3d(x, y, z, eps); ny as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_normalize_3d_z(x: c_double, y: c_double, z: c_double, eps: c_double) -> c_double {
    let (_,_,nz,_) = geometry::safe_normalize_3d(x, y, z, eps); nz as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_normalize_3d_len(x: c_double, y: c_double, z: c_double, eps: c_double) -> c_double {
    let (_,_,_,len) = geometry::safe_normalize_3d(x, y, z, eps); len as c_double
}
#[no_mangle]
pub extern "C" fn vn_dot_3d(ax: c_double, ay: c_double, az: c_double, bx: c_double, by: c_double, bz: c_double) -> c_double {
    geometry::dot_3d(ax, ay, az, bx, by, bz) as c_double
}
#[no_mangle] pub extern "C" fn vn_cross_3d_x(ax: c_double, ay: c_double, az: c_double, bx: c_double, by: c_double, bz: c_double) -> c_double {
    geometry::cross_3d_x(ax, ay, az, bx, by, bz) as c_double
}
#[no_mangle] pub extern "C" fn vn_cross_3d_y(ax: c_double, ay: c_double, az: c_double, bx: c_double, by: c_double, bz: c_double) -> c_double {
    geometry::cross_3d_y(ax, ay, az, bx, by, bz) as c_double
}
#[no_mangle] pub extern "C" fn vn_cross_3d_z(ax: c_double, ay: c_double, az: c_double, bx: c_double, by: c_double, bz: c_double) -> c_double {
    geometry::cross_3d_z(ax, ay, az, bx, by, bz) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_length_2d(x: c_double, y: c_double, eps: c_double) -> c_double {
    geometry::safe_length_2d(x, y, eps) as c_double
}
#[no_mangle]
pub extern "C" fn vn_safe_length_3d(x: c_double, y: c_double, z: c_double, eps: c_double) -> c_double {
    geometry::safe_length_3d(x, y, z, eps) as c_double
}


// ============================================================
// 常量导出 — Python 查表，零魔法数字
// 对照《物理运算常参清单》[01]-[32]
// ============================================================

// [03] 数学常量
#[no_mangle]
pub extern "C" fn vn_pi() -> c_double { constitute::PI as c_double }
#[no_mangle]
pub extern "C" fn vn_tau() -> c_double { constitute::TAU as c_double }
#[no_mangle]
pub extern "C" fn vn_sqrt2() -> c_double { constitute::SQRT2 as c_double }
#[no_mangle]
pub extern "C" fn vn_sqrt3() -> c_double { constitute::SQRT3 as c_double }
#[no_mangle]
pub extern "C" fn vn_golden_ratio() -> c_double { constitute::GOLDEN_RATIO as c_double }
#[no_mangle]
pub extern "C" fn vn_ln2() -> c_double { constitute::LN2 as c_double }
#[no_mangle]
pub extern "C" fn vn_ln10() -> c_double { constitute::LN10 as c_double }
#[no_mangle]
pub extern "C" fn vn_e() -> c_double { constitute::E as c_double }

// [01] 时空底线
#[no_mangle]
pub extern "C" fn vn_c_light() -> c_double { constitute::C_LIGHT as c_double }
#[no_mangle]
pub extern "C" fn vn_g_earth() -> c_double { constitute::G_EARTH as c_double }
#[no_mangle]
pub extern "C" fn vn_g_moon() -> c_double { constitute::G_MOON as c_double }
#[no_mangle]
pub extern "C" fn vn_g_jupiter() -> c_double { constitute::G_JUPITER as c_double }
#[no_mangle]
pub extern "C" fn vn_p_atm() -> c_double { constitute::P_ATM as c_double }
#[no_mangle]
pub extern "C" fn vn_kb() -> c_double { constitute::KB as c_double }

// [21] 计算与数值底线
#[no_mangle]
pub extern "C" fn vn_epsilon() -> c_double { constitute::EPSILON_MACHINE as c_double }
#[no_mangle]
pub extern "C" fn vn_cfl_safe() -> c_double { constitute::CFL_SAFE as c_double }
#[no_mangle]
pub extern "C" fn vn_cfl_number() -> c_double { constitute::CFL_NUMBER as c_double }
#[no_mangle]
pub extern "C" fn vn_cutoff() -> c_double { constitute::CUTOFF_STRESS as c_double }
#[no_mangle]
pub extern "C" fn vn_relaxation() -> c_double { constitute::RELAXATION_FACTOR as c_double }
#[no_mangle]
pub extern "C" fn vn_tolerance() -> c_double { constitute::TOLERANCE_CONVERGE as c_double }

// [22] 自由能与主动推理
#[no_mangle]
pub extern "C" fn vn_temperature_explore() -> c_double { constitute::TEMPERATURE_EXPLORE as c_double }
#[no_mangle]
pub extern "C" fn vn_precision_weight() -> c_double { constitute::PRECISION_WEIGHT as c_double }
#[no_mangle]
pub extern "C" fn vn_kl_divergence_cap() -> c_double { constitute::KL_DIVERGENCE_CAP as c_double }
#[no_mangle]
pub extern "C" fn vn_discount_future() -> c_double { constitute::DISCOUNT_FUTURE as c_double }

// [23] 闭环与抗饱和
#[no_mangle]
pub extern "C" fn vn_kp() -> c_double { constitute::KP as c_double }
#[no_mangle]
pub extern "C" fn vn_ki() -> c_double { constitute::KI as c_double }
#[no_mangle]
pub extern "C" fn vn_kd() -> c_double { constitute::KD as c_double }
#[no_mangle]
pub extern "C" fn vn_anti_windup_limit() -> c_double { constitute::ANTI_WINDUP_LIMIT as c_double }
#[no_mangle]
pub extern "C" fn vn_derivative_filter() -> c_double { constitute::DERIVATIVE_FILTER as c_double }

// [24] 几何与网格流形
#[no_mangle]
pub extern "C" fn vn_jacobian_determinant() -> c_double { constitute::JACOBIAN_DETERMINANT as c_double }
#[no_mangle]
pub extern "C" fn vn_cell_volume() -> c_double { constitute::CELL_VOLUME as c_double }
#[no_mangle]
pub extern "C" fn vn_face_area() -> c_double { constitute::FACE_AREA as c_double }
#[no_mangle]
pub extern "C" fn vn_aspect_ratio() -> c_double { constitute::ASPECT_RATIO as c_double }

// [25] 信号滤波与阻尼
#[no_mangle]
pub extern "C" fn vn_tau_cutoff() -> c_double { constitute::TAU_CUTOFF as c_double }
#[no_mangle]
pub extern "C" fn vn_zeta_damping() -> c_double { constitute::ZETA_DAMPING as c_double }

// [26] 误差度量
#[no_mangle]
pub extern "C" fn vn_huber_delta() -> c_double { constitute::HUBER_DELTA as c_double }

// [27] 几何代数与反演映射
#[no_mangle]
pub extern "C" fn vn_inv_sqrt_magic() -> c_double { constitute::INV_SQRT_MAGIC as c_double }

// [28] 状态机抗震荡
#[no_mangle]
pub extern "C" fn vn_hysteresis_band() -> c_double { constitute::HYSTERESIS_BAND as c_double }

// [29] 时间积分与演化
#[no_mangle]
pub extern "C" fn vn_dt() -> c_double { constitute::DT as c_double }

// [30] 随机涨落与热力学
#[no_mangle]
pub extern "C" fn vn_sigma_noise() -> c_double { constitute::SIGMA_NOISE as c_double }

// [31] 反停滞与热救援
#[no_mangle]
pub extern "C" fn vn_stagnation_threshold() -> c_double { constitute::STAGNATION_THRESHOLD as c_double }
#[no_mangle]
pub extern "C" fn vn_thermal_kick_strength() -> c_double { constitute::THERMAL_KICK_STRENGTH as c_double }
#[no_mangle]
pub extern "C" fn vn_annealing_cooling_rate() -> c_double { constitute::ANNEALING_COOLING_RATE as c_double }
#[no_mangle]
pub extern "C" fn vn_entropy_floor() -> c_double { constitute::ENTROPY_FLOOR as c_double }

// [32] 易错公式环境变量
#[no_mangle]
pub extern "C" fn vn_cfl_safe_convective() -> c_double { constitute::CFL_SAFE_CONVECTIVE as c_double }
#[no_mangle]
pub extern "C" fn vn_cfl_safe_diffusive() -> c_double { constitute::CFL_SAFE_DIFFUSIVE as c_double }
#[no_mangle]
pub extern "C" fn vn_boussinesq_sign_ydown() -> c_double { constitute::BOUSSINESQ_SIGN_YDOWN as c_double }
#[no_mangle]
pub extern "C" fn vn_phase_sharpness() -> c_double { constitute::PHASE_SHARPNESS as c_double }
#[no_mangle]
pub extern "C" fn vn_stagnation_check_interval() -> i64 { constitute::STAGNATION_CHECK_INTERVAL }

// [01] 更多天体重力
#[no_mangle]
pub extern "C" fn vn_g_mars() -> c_double { constitute::G_MARS as c_double }
#[no_mangle]
pub extern "C" fn vn_g_venus() -> c_double { constitute::G_VENUS as c_double }
#[no_mangle]
pub extern "C" fn vn_g_sun() -> c_double { constitute::G_SUN as c_double }

// [01] 基本物理常量
#[no_mangle]
pub extern "C" fn vn_stefan_boltzmann() -> c_double { constitute::STEFAN_BOLTZMANN as c_double }
#[no_mangle]
pub extern "C" fn vn_avogadro() -> c_double { constitute::AVOGADRO as c_double }
#[no_mangle]
pub extern "C" fn vn_r_gas() -> c_double { constitute::R_GAS as c_double }
#[no_mangle]
pub extern "C" fn vn_planck() -> c_double { constitute::PLANCK as c_double }
#[no_mangle]
pub extern "C" fn vn_elementary_charge() -> c_double { constitute::ELEMENTARY_CHARGE as c_double }
#[no_mangle]
pub extern "C" fn vn_faraday() -> c_double { constitute::FARADAY as c_double }
#[no_mangle]
pub extern "C" fn vn_permittivity_vacuum() -> c_double { constitute::PERMITTIVITY_VACUUM as c_double }
#[no_mangle]
pub extern "C" fn vn_permeability_vacuum() -> c_double { constitute::PERMEABILITY_VACUUM as c_double }

// [01] 大气与热学
#[no_mangle]
pub extern "C" fn vn_speed_sound_air() -> c_double { constitute::SPEED_SOUND_AIR as c_double }
#[no_mangle]
pub extern "C" fn vn_molar_mass_air() -> c_double { constitute::MOLAR_MASS_AIR as c_double }
#[no_mangle]
pub extern "C" fn vn_specific_heat_air_cp() -> c_double { constitute::SPECIFIC_HEAT_AIR_CP as c_double }
#[no_mangle]
pub extern "C" fn vn_specific_heat_water_cp() -> c_double { constitute::SPECIFIC_HEAT_WATER_CP as c_double }
#[no_mangle]
pub extern "C" fn vn_latent_heat_vaporization_water() -> c_double { constitute::LATENT_HEAT_VAPORIZATION_WATER as c_double }
#[no_mangle]
pub extern "C" fn vn_thermal_conductivity_air() -> c_double { constitute::THERMAL_CONDUCTIVITY_AIR as c_double }
#[no_mangle]
pub extern "C" fn vn_thermal_conductivity_water() -> c_double { constitute::THERMAL_CONDUCTIVITY_WATER as c_double }
#[no_mangle]
pub extern "C" fn vn_triple_point_water() -> c_double { constitute::TRIPLE_POINT_WATER as c_double }
#[no_mangle]
pub extern "C" fn vn_absolute_zero_c() -> c_double { constitute::ABSOLUTE_ZERO_C as c_double }

// [33] 优化器默认参数
#[no_mangle]
pub extern "C" fn vn_adam_beta1() -> c_double { constitute::ADAM_BETA1 as c_double }
#[no_mangle]
pub extern "C" fn vn_adam_beta2() -> c_double { constitute::ADAM_BETA2 as c_double }
#[no_mangle]
pub extern "C" fn vn_default_lr() -> c_double { constitute::DEFAULT_LR as c_double }
#[no_mangle]
pub extern "C" fn vn_leaky_relu_alpha() -> c_double { constitute::LEAKY_RELU_ALPHA as c_double }

// [34] 金融默认参数
#[no_mangle]
pub extern "C" fn vn_trading_days_per_year() -> i64 { constitute::TRADING_DAYS_PER_YEAR }
#[no_mangle]
pub extern "C" fn vn_risk_free_rate() -> c_double { constitute::RISK_FREE_RATE as c_double }

// [35] 傅里叶与频谱
#[no_mangle]
pub extern "C" fn vn_fft_min_size() -> i64 { constitute::FFT_MIN_SIZE as i64 }

// [36] 卡尔曼滤波
#[no_mangle]
pub extern "C" fn vn_kalman_process_noise() -> c_double { constitute::KALMAN_PROCESS_NOISE as c_double }
#[no_mangle]
pub extern "C" fn vn_kalman_measurement_noise() -> c_double { constitute::KALMAN_MEASUREMENT_NOISE as c_double }
#[no_mangle]
pub extern "C" fn vn_kalman_initial_covariance() -> c_double { constitute::KALMAN_INITIAL_COVARIANCE as c_double }

// [37] 统计与相关
#[no_mangle]
pub extern "C" fn vn_correlation_floor() -> c_double { constitute::CORRELATION_FLOOR as c_double }
#[no_mangle]
pub extern "C" fn vn_variance_floor() -> c_double { constitute::VARIANCE_FLOOR as c_double }
#[no_mangle]
pub extern "C" fn vn_min_samples() -> i64 { constitute::MIN_SAMPLES as i64 }

// [38] 卷积与图像
#[no_mangle]
pub extern "C" fn vn_gaussian_sigma_default() -> c_double { constitute::GAUSSIAN_SIGMA_DEFAULT as c_double }
#[no_mangle]
pub extern "C" fn vn_gaussian_radius_default() -> i64 { constitute::GAUSSIAN_RADIUS_DEFAULT as i64 }
#[no_mangle]
pub extern "C" fn vn_sobel_scale() -> c_double { constitute::SOBEL_SCALE as c_double }

