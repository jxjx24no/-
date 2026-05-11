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
// 金融工程 — 收益/风险/期权定价
// 全部用 mask_one 消灭 if 分支
// 修复：NaN穿透掩码！0*NaN=NaN，必须从源头防爆
// ============================================================
use crate::prob::norm_cdf;
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 对数收益率
pub fn log_return(p1: f64, p2: f64) -> f64 {
    ops::safe_log(p2 / p1.max(EPSILON_MACHINE))
}

/// 简单收益率
pub fn simple_return(p1: f64, p2: f64) -> f64 {
    (p2 - p1) / p1.max(EPSILON_MACHINE)
}

/// Sharpe比率
pub fn sharpe_ratio(mean: f64, std: f64, risk_free: f64) -> f64 {
    (mean - risk_free) / std.max(EPSILON_MACHINE)
}

/// 年化波动率
pub fn volatility_annualized(std: f64, periods_per_year: f64) -> f64 {
    std * periods_per_year.max(EPSILON_MACHINE).sqrt()
}

/// Black-Scholes看涨期权价格
/// 无分支：t<=0时掩码返回内在价值
/// 修复：ln(S/K)在K=0时NaN穿透掩码！改用safe_log从源头防爆
/// 修复：(-r*t).exp()溢出！负利率+长期限→Inf！改用safe_exp从源头防爆
pub fn black_scholes_call(s: f64, k: f64, r: f64, t: f64, sigma: f64) -> f64 {
    let valid_t = ops::mask_one(t > 0.0);
    let intrinsic = (s - k).max(0.0);
    let safe_sigma = sigma.max(EPSILON_MACHINE);
    let sqrt_t = t.max(EPSILON_MACHINE).sqrt();
    // ★ safe_log从源头防爆，杜绝NaN穿透mask
    let d1 = (ops::safe_log(s / k.max(EPSILON_MACHINE)) + (r + 0.5*safe_sigma*safe_sigma) * t) / (safe_sigma * sqrt_t);
    let d2 = d1 - safe_sigma * sqrt_t;
    // ★ safe_exp防爆：-r*t为正大数时返回exp(700)而非Inf
    let bs_val = s * norm_cdf(d1) - k * ops::safe_exp(-r * t) * norm_cdf(d2);
    valid_t * bs_val + (1.0 - valid_t) * intrinsic
}

/// Black-Scholes看跌期权价格
/// 修复：同call，safe_exp防爆
pub fn black_scholes_put(s: f64, k: f64, r: f64, t: f64, sigma: f64) -> f64 {
    let valid_t = ops::mask_one(t > 0.0);
    let intrinsic = (k - s).max(0.0);
    let safe_sigma = sigma.max(EPSILON_MACHINE);
    let sqrt_t = t.max(EPSILON_MACHINE).sqrt();
    let d1 = (ops::safe_log(s / k.max(EPSILON_MACHINE)) + (r + 0.5*safe_sigma*safe_sigma) * t) / (safe_sigma * sqrt_t);
    let d2 = d1 - safe_sigma * sqrt_t;
    // ★ safe_exp防爆
    let bs_val = k * ops::safe_exp(-r * t) * norm_cdf(-d2) - s * norm_cdf(-d1);
    valid_t * bs_val + (1.0 - valid_t) * intrinsic
}
