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
// 随机过程 — 金融/物理/排队论/事件仿真
// 修复：NaN穿透 + ln_factorial n=0时0*(-Inf)=NaN
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 几何布朗运动(GBM)单步
pub fn gbm_step(price: f64, mu: f64, sigma: f64, dt: f64, rand_normal: f64) -> f64 {
    let safe_dt = dt.max(0.0);
    let safe_sigma = sigma.max(0.0);
    let drift = (mu - 0.5 * safe_sigma * safe_sigma) * safe_dt;
    let diffusion = safe_sigma * safe_dt.sqrt() * rand_normal;
    price * ops::safe_exp(drift + diffusion)
}

/// Ornstein-Uhlenbeck单步
pub fn ou_step(x: f64, mu: f64, theta: f64, sigma: f64, dt: f64, rand_normal: f64) -> f64 {
    let safe_dt = dt.max(EPSILON_MACHINE);
    let safe_theta = theta.max(EPSILON_MACHINE);
    let safe_sigma = sigma.max(0.0);
    let exp_factor = ops::safe_exp(-safe_theta * safe_dt);
    let mean = mu + (x - mu) * exp_factor;
    let variance = safe_sigma * safe_sigma / (2.0 * safe_theta) * (1.0 - exp_factor * exp_factor);
    mean + variance.max(0.0).sqrt() * rand_normal
}

/// 泊松分布概率
pub fn poisson_prob(k: f64, lambda: f64) -> f64 {
    let k_int = (k.max(0.0) as u32).min(170);
    let valid = ops::mask_one(lambda > 0.0);
    let is_k0 = ops::mask_one(k_int == 0);
    let log_prob = (k_int as f64) * ops::safe_log(lambda) - lambda - ln_factorial(k_int);
    valid * ops::safe_exp(log_prob) + (1.0 - valid) * is_k0
}

/// 指数分布CDF
pub fn exponential_cdf(x: f64, lambda: f64) -> f64 {
    let valid = ops::mask_one((lambda > 0.0) & (x >= 0.0));
    valid * (1.0 - ops::safe_exp(-lambda * x))
}

/// 对数阶乘：无分支版
/// 修复：n=0时 n_f*ln(n_f) = 0*(-Inf) = NaN穿透mask！
/// 改用safe_log让large_result始终有限，0*有限=0
fn ln_factorial(n: u32) -> f64 {
    let n_f = n as f64;
    // 小数精确计算（固定19步循环，mask选择参与项）
    let mut small_result = 0.0;
    for i in 2..=20u32 {
        let mask = (i <= n) as i32 as f64;
        small_result += mask * (i as f64).ln();
    }
    // ★ Stirling近似：safe_log防爆，n=0时large_result有限
    let safe_n_f = n_f.max(EPSILON_MACHINE);
    let large_result = n_f * ops::safe_log(safe_n_f) - n_f
                     + 0.5 * ops::safe_log(std::f64::consts::TAU * safe_n_f);
    // 无分支选择
    let use_small = (n <= 20) as i32 as f64;
    use_small * small_result + (1.0 - use_small) * large_result
}
