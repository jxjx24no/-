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
// 概率分布 — 统计/金融/AI的数学根基
// 彻底消灭 if-else，用 sigmoid 掩码混合三段Acklam
// ============================================================
use crate::ops;

/// 误差函数近似 (Abramowitz & Stegun 7.1.26)
pub fn erf(x: f64) -> f64 {
    let a1 =  0.254829592;
    let a2 = -0.284496736;
    let a3 =  1.421413741;
    let a4 = -1.453152027;
    let a5 =  1.061405429;
    let p  =  0.3275911;
    let sign = x.signum();
    let ax = x.abs();
    let t = 1.0 / (1.0 + p * ax);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-ax * ax).exp();
    sign * y
}

/// 标准正态分布PDF
pub fn norm_pdf(x: f64) -> f64 {
    let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
    (-0.5 * x * x).exp() / sqrt_2pi
}

/// 标准正态分布CDF
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / (2.0_f64).sqrt()))
}

/// 标准正态分布逆CDF（分位函数）
/// 无分支版：三段Acklam用sigmoid掩码混合，消灭 if-else if-else
/// 关键修复：w_low = 1 - sigmoid，低尾p<p_low时权重应为1而非0！
pub fn norm_inv(p: f64) -> f64 {
    let p = p.max(1e-15).min(1.0 - 1e-15);

    let a = [-3.969683028665376e+01,  2.209460984245205e+02,
             -2.759285104469687e+02,  1.383577518672690e+02,
             -3.066479806614716e+01,  2.506628277459239e+00];
    let b = [-5.447609879822406e+01,  1.615858368580409e+02,
             -1.556989798598866e+02,  6.680131188771972e+01,
             -1.328068155288572e+01];
    let c = [-7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
              4.374664141464968e+00,  2.938163982698783e+00];
    let d = [ 7.784695709041462e-03,  3.224671290700398e-01,
              2.445134137142996e+00,  3.754408661907416e+00];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    // 低尾：p << p_low 时权重应为1
    let q_low = (-2.0 * p.ln()).sqrt();
    let r_low = (((((c[0]*q_low+c[1])*q_low+c[2])*q_low+c[3])*q_low+c[4])*q_low+c[5])
              / ((((d[0]*q_low+d[1])*q_low+d[2])*q_low+d[3])*q_low+1.0);

    // 中段
    let q_mid = p - 0.5;
    let r_mid = q_mid * q_mid;
    let r_mid_val = (((((a[0]*r_mid+a[1])*r_mid+a[2])*r_mid+a[3])*r_mid+a[4])*r_mid+a[5])*q_mid
                  / (((((b[0]*r_mid+b[1])*r_mid+b[2])*r_mid+b[3])*r_mid+b[4])*r_mid+1.0);

    // 高尾：p >> p_high 时权重应为1
    let q_high = (-2.0 * (1.0 - p).ln()).sqrt();
    let r_high = -(((((c[0]*q_high+c[1])*q_high+c[2])*q_high+c[3])*q_high+c[4])*q_high+c[5])
                / ((((d[0]*q_high+d[1])*q_high+d[2])*q_high+d[3])*q_high+1.0);

    // ★ 修复：sigmoid(p, p_low, 1e6) 在 p<p_low 时≈0，需要取反！
    let w_low  = 1.0 - ops::sigmoid(p, p_low, 1e6);   // p<p_low→1, p>p_low→0
    let w_high = ops::sigmoid(p, p_high, 1e6);          // p<p_high→0, p>p_high→1
    let w_mid  = 1.0 - w_low - w_high;                  // 中段：p在中间→1

    w_low * r_low + w_mid * r_mid_val + w_high * r_high
}
