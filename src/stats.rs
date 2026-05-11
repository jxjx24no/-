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
// 统计基础 — 均值/方差/相关/自相关
// 修复：usize下溢恐慌 + 分支违规
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// Welford在线均值更新
pub fn welford_mean(count: u64, old_mean: f64, new_value: f64) -> f64 {
    let n = (count + 1) as f64;
    old_mean + (new_value - old_mean) / n
}

/// Welford在线M2更新
pub fn welford_m2(count: u64, old_mean: f64, old_m2: f64, new_value: f64) -> (f64, f64) {
    let n = (count + 1) as f64;
    let new_mean = old_mean + (new_value - old_mean) / n;
    let delta = new_value - old_mean;
    let new_m2 = old_m2 + delta * (new_value - new_mean);
    (new_mean, new_m2)
}

/// 样本方差（无偏：除以n-1）
pub fn welford_variance(m2: f64, count: u64) -> f64 {
    let valid = ops::mask_one(count > 1);
    valid * m2 / count.saturating_sub(1).max(1) as f64
}

/// 总体方差（除以n）
pub fn welford_variance_pop(m2: f64, count: u64) -> f64 {
    let valid = ops::mask_one(count > 0);
    valid * m2 / count.max(1) as f64
}

/// 皮尔逊相关系数
pub fn pearson_correlation(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let valid_n = ops::mask_one(n > 0);
    let n_f = n.max(1) as f64;
    let mut sum_x = 0.0; let mut sum_y = 0.0;
    let mut sum_xy = 0.0; let mut sum_x2 = 0.0; let mut sum_y2 = 0.0;
    for i in 0..n {
        sum_x += x[i]; sum_y += y[i];
        sum_xy += x[i] * y[i];
        sum_x2 += x[i] * x[i]; sum_y2 += y[i] * y[i];
    }
    let num = sum_xy - sum_x * sum_y / n_f;
    let den_x = sum_x2 - sum_x * sum_x / n_f;
    let den_y = sum_y2 - sum_y * sum_y / n_f;
    let den = (den_x * den_y).sqrt();
    let valid_den = ops::mask_one(den >= EPSILON_MACHINE);
    valid_n * valid_den * (num / den.max(EPSILON_MACHINE)).max(-1.0).min(1.0)
}

/// 自相关系数（滞后lag）
/// 修复：if i+lag<n分支 → 掩码+钳制索引
pub fn autocorrelation(signal: &[f64], lag: usize) -> f64 {
    let n = signal.len();
    let valid = ops::mask_one((n > 0) & (lag < n));
    let n_f = n.max(1) as f64;
    let mut mean = 0.0;
    for &x in signal { mean += x; }
    mean /= n_f;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let d = signal[i] - mean;
        den += d * d;
        // ★ 无分支：掩码×安全索引
        let idx = i + lag;
        let idx_valid = (idx < n) as i32 as f64;
        let safe_idx = idx.min(n - 1);
        num += idx_valid * d * (signal[safe_idx] - mean);
    }
    let valid_den = ops::mask_one(den >= EPSILON_MACHINE);
    valid * valid_den * (num / den.max(EPSILON_MACHINE))
}

/// 协方差（无偏：除以n-1）
/// 修复：usize下溢恐慌！(n-1)在n=0时panic
pub fn covariance(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let valid = ops::mask_one(n > 1);
    let n_f = n.max(1) as f64;
    let mut mx = 0.0; let mut my = 0.0;
    for i in 0..n { mx += x[i]; my += y[i]; }
    mx /= n_f; my /= n_f;
    let mut cov = 0.0;
    for i in 0..n { cov += (x[i] - mx) * (y[i] - my); }
    // ★ saturating_sub消灭usize下溢恐慌
    valid * cov / (n.saturating_sub(1).max(1) as f64)
}

/// 均值（单遍Welford）
pub fn mean(data: &[f64]) -> f64 {
    let mut m = 0.0;
    for (i, &x) in data.iter().enumerate() { m = welford_mean(i as u64, m, x); }
    m
}

/// 样本标准差
pub fn std_dev(data: &[f64]) -> f64 {
    let valid = ops::mask_one(data.len() > 1);
    let mut m = 0.0; let mut m2 = 0.0;
    for (i, &x) in data.iter().enumerate() {
        let (nm, nm2) = welford_m2(i as u64, m, m2, x);
        m = nm; m2 = nm2;
    }
    valid * welford_variance(m2, data.len() as u64).sqrt()
}
