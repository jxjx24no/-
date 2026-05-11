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
// 优化器 — ML/控制/金融/工程优化
// Adam偏置校正手写几乎必错，每篇论文实现都不一样
// ============================================================
use crate::constitute::EPSILON_MACHINE;

/// 梯度下降单步: x_new = x - lr * gradient
/// 最基础优化器
pub fn gradient_descent_step(x: f64, gradient: f64, lr: f64) -> f64 {
    x - lr * gradient
}

/// 动量优化器 - 返回新位置
/// v = β·v + g; x_new = x - lr·v
pub fn momentum_step_x(x: f64, velocity: f64, gradient: f64, lr: f64, beta: f64) -> f64 {
    let new_v = momentum_step_v(velocity, gradient, beta);
    x - lr * new_v
}

/// 动量优化器 - 返回新速度
pub fn momentum_step_v(velocity: f64, gradient: f64, beta: f64) -> f64 {
    beta * velocity + gradient
}

/// Adam优化器 - 返回新位置
/// 终结手写Adam偏置校正搞反/忘写/公式不一致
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

/// m_hat = m/(1-β1^t), v_hat = v/(1-β2^t)
/// x_new = x - lr · m_hat / (√v_hat + ε)
pub fn adam_step_x(
    x: f64, m: f64, v: f64, gradient: f64,
    lr: f64, beta1: f64, beta2: f64, step: i64, eps: f64,
) -> f64 {
    let new_m = adam_step_m(m, gradient, beta1);
    let new_v = adam_step_v(v, gradient, beta2);
    // step从1开始，0时修正为1防止偏置校正分母为零
    let safe_step = step.max(1) as i32;
    let bias_corr1 = (1.0 - beta1.powi(safe_step)).max(EPSILON_MACHINE);
    let bias_corr2 = (1.0 - beta2.powi(safe_step)).max(EPSILON_MACHINE);
    let m_hat = new_m / bias_corr1;
    let v_hat = new_v / bias_corr2;
    x - lr * m_hat / (v_hat.sqrt() + eps)
}

/// Adam优化器 - 返回新一阶矩
pub fn adam_step_m(m: f64, gradient: f64, beta1: f64) -> f64 {
    beta1 * m + (1.0 - beta1) * gradient
}

/// Adam优化器 - 返回新二阶矩
pub fn adam_step_v(v: f64, gradient: f64, beta2: f64) -> f64 {
    beta2 * v + (1.0 - beta2) * gradient * gradient
}

/// RMSProp优化器 - 返回新位置
pub fn rmsprop_step_x(x: f64, v: f64, gradient: f64, lr: f64, beta: f64, eps: f64) -> f64 {
    let new_v = rmsprop_step_v(v, gradient, beta);
    x - lr * gradient / (new_v.sqrt() + eps)
}

/// RMSProp优化器 - 返回新累积方差
pub fn rmsprop_step_v(v: f64, gradient: f64, beta: f64) -> f64 {
    beta * v + (1.0 - beta) * gradient * gradient
}
