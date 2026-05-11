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
// 卡尔曼滤波 — 传感器融合/导航/金融/控制
// 卡平衡修复：Q=0时P→0拒绝观测，必须注入过程噪声底噪
// ============================================================
use crate::constitute::{EPSILON_MACHINE, ENTROPY_FLOOR};


/// 标量卡尔曼滤波器状态
#[derive(Clone, Copy, Debug)]
pub struct KalmanState {
    pub estimate: f64,
    pub error_covariance: f64,
}

impl KalmanState {
    pub fn new(initial_estimate: f64, initial_covariance: f64) -> Self {
        KalmanState {
            estimate: initial_estimate,
            error_covariance: initial_covariance.max(EPSILON_MACHINE),
        }
    }
}

/// 标量卡尔曼预测步
/// P_pred = P + Q
/// 卡平衡修复：Q=0时P单调递减→0=热寂！强制注入ENTROPY_FLOOR
pub fn kalman_predict(state: &KalmanState, process_noise: f64) -> KalmanState {
    let safe_q = process_noise.max(ENTROPY_FLOOR);
    KalmanState {
        estimate: state.estimate,
        error_covariance: state.error_covariance + safe_q,
    }
}

/// 标量卡尔曼更新步
/// K = P / (P + R)
/// x_new = x + K*(z - x)
/// P_new = (1 - K) * P
pub fn kalman_update(state: &KalmanState, measurement: f64, measurement_noise: f64) -> KalmanState {
    #[allow(non_snake_case)]
    let safe_R = measurement_noise.max(EPSILON_MACHINE);
    let gain = state.error_covariance / (state.error_covariance + safe_R);
    KalmanState {
        estimate: state.estimate + gain * (measurement - state.estimate),
        error_covariance: ((1.0 - gain) * state.error_covariance).max(EPSILON_MACHINE),
    }
}

/// 标量卡尔曼完整步骤（预测+更新）
pub fn kalman_step(
    state: &KalmanState,
    measurement: f64,
    process_noise: f64,
    measurement_noise: f64,
) -> KalmanState {
    let predicted = kalman_predict(state, process_noise);
    kalman_update(&predicted, measurement, measurement_noise)
}

/// Alpha-Beta滤波器单步（简化的卡尔曼）
pub fn alpha_beta_step(
    pos: f64, vel: f64, measurement: f64, dt: f64, alpha: f64, beta: f64,
) -> (f64, f64) {
    let safe_dt = dt.max(EPSILON_MACHINE);
    let predicted_pos = pos + vel * safe_dt;
    let residual = measurement - predicted_pos;
    let new_pos = predicted_pos + alpha * residual;
    let new_vel = vel + (beta / safe_dt) * residual;
    (new_pos, new_vel)
}
