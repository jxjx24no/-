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
// 负熵与自由能核心
// 修复：softmax_sample分支违规 + 用safe_exp统一防爆
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 布辛尼斯克浮力
pub fn boussinesq_buoyancy(g: f64, alpha_thermal: f64, t_local: f64, t_ref: f64) -> f64 {
    -g * alpha_thermal * (t_local - t_ref)
}

/// 最小化自由能 = 最大化负熵
pub fn variational_free_energy(pred_err: f64, complexity: f64) -> f64 {
    pred_err + complexity
}

/// 对数压缩，消灭高维灾难
pub fn ln_compress(raw: f64) -> f64 {
    (raw.abs() + 1.0).ln()
}

/// softmax采样温度 [22]
/// 修复：(1) 消灭if sum<=0分支 (2) 用safe_exp统一防爆
pub fn softmax_sample(values: &[f64], temperature: f64) -> Vec<f64> {
    let temperature = temperature.max(EPSILON_MACHINE);
    if values.is_empty() { return vec![]; } // 结构守卫，无法消除
    let max_val = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    // ★ safe_exp统一防爆（虽然max减去后不会溢出，但风格统一）
    let exps: Vec<f64> = values
        .iter()
        .map(|v| ops::safe_exp((v - max_val) / temperature))
        .collect();
    let sum: f64 = exps.iter().sum();
    // ★ 无分支：sum<=0时用uniform替代，mask切换
    let valid_sum = sum.max(EPSILON_MACHINE);
    let n = values.len() as f64;
    let uniform = 1.0 / n;
    let use_uniform = ops::mask_one(sum <= 0.0);
    exps.iter()
        .map(|e| {
            let normalized = e / valid_sum;
            use_uniform * uniform + (1.0 - use_uniform) * normalized
        })
        .collect()
}
