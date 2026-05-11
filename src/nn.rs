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
// 神经网络原语 — 激活/损失/相似度
// 全部用库内算子防爆，统一风格
// ============================================================
use crate::constitute::{EPSILON_MACHINE, PI};
use crate::ops;

/// ReLU: max(0, x)
pub fn relu(x: f64) -> f64 {
    ops::positive_flux(x) // ✅ 纯算术 0.5*(x + |x|)，绝对无分支
}

/// Leaky ReLU: max(αx, x)
pub fn leaky_relu(x: f64, alpha: f64) -> f64 {
    alpha * x + (1.0 - alpha) * ops::positive_flux(x) // ✅ 纯算术无分支
}

/// Softplus: ln(1 + e^x)，ReLU的连续可导版
/// 无分支版：x.max(0) + ln(1 + exp(-|x|))
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + ops::safe_exp(-x.abs()).ln_1p()
}

/// GELU: x · Φ(x)，Gaussian Error Linear Unit
/// Transformer标配
pub fn gelu(x: f64) -> f64 {
    let sqrt_2_over_pi = (2.0 / PI).sqrt();
    let inner = sqrt_2_over_pi * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Swish/SiLU: x · σ(x)，自门控激活
/// 卡平衡修复：用sigmoid替代手写，统一防爆
pub fn swish(x: f64) -> f64 {
    x * ops::sigmoid(x, 0.0, 1.0)
}

/// 二元交叉熵: -(t·ln(p) + (1-t)·ln(1-p))
pub fn binary_cross_entropy(prediction: f64, target: f64, eps: f64) -> f64 {
    let safe_p = prediction.max(eps).min(1.0 - eps);
    -(target * ops::safe_log(safe_p) + (1.0 - target) * ops::safe_log(1.0 - safe_p))
}

/// 分类交叉熵: -t·ln(p)
pub fn categorical_cross_entropy(prediction: f64, target: f64, eps: f64) -> f64 {
    -target * ops::safe_log(prediction.max(eps))
}

/// 2D余弦相似度: (a·b)/(|a|·|b|)
pub fn cosine_similarity_2d(ax: f64, ay: f64, bx: f64, by: f64, eps: f64) -> f64 {
    let m_a = ax.abs().max(ay.abs()).max(EPSILON_MACHINE);
    let m_b = bx.abs().max(by.abs()).max(EPSILON_MACHINE);
    let nax = ax / m_a; let nay = ay / m_a;
    let nbx = bx / m_b; let nby = by / m_b;
    let dot = nax * nbx + nay * nby;
    let norm_a = (nax * nax + nay * nay).sqrt();
    let norm_b = (nbx * nbx + nby * nby).sqrt();
    dot / (norm_a * norm_b + eps)
}

/// KL散度: p·ln(p/q)
pub fn kl_divergence(p: f64, q: f64, eps: f64) -> f64 {
    let safe_p = p.max(eps);
    let safe_q = q.max(eps);
    safe_p * ops::safe_log(safe_p / safe_q)
}
