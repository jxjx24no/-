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
// 卷积与图像算子 — 信号处理/图像/深度学习的根基
// 修复：usize下溢恐慌 + 分支违规 → 全部转isize+掩码
// ============================================================
use crate::constitute::EPSILON_MACHINE;


/// 1D卷积（full模式，输出长度 = n + k - 1）
/// 修复：分支违规 → 掩码边界
pub fn conv1d(signal: &[f64], kernel: &[f64]) -> Vec<f64> {
    let n = signal.len();
    let k = kernel.len();
    if n == 0 || k == 0 { return vec![]; }
    let out_len = n + k - 1;
    let mut result = vec![0.0; out_len];
    for i in 0..out_len {
        let mut sum = 0.0;
        for j in 0..k {
            let s_idx = (i as isize) - (j as isize);
            // ★ 无分支边界：掩码选择，安全索引钳制
            let valid = ((s_idx >= 0) & ((s_idx as usize) < n)) as i32 as f64;
            let safe_idx = s_idx.max(0) as usize;
            let safe_idx = safe_idx.min(n - 1);
            sum += valid * signal[safe_idx] * kernel[j];
        }
        result[i] = sum;
    }
    result
}

/// 2D 3x3卷积（same模式，边界零填充）
/// 修复：usize下溢恐慌！i+ki-1在i=0,ki=0时usize下溢→panic
/// 修复：if分支 → 掩码+钳制索引
pub fn conv2d_3x3(field: &[f64], nx: usize, ny: usize, kernel: &[f64; 9]) -> Vec<f64> {
    if nx == 0 || ny == 0 { return vec![]; }
    let mut result = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let mut sum = 0.0;
            for kj in 0..3usize {
                for ki in 0..3usize {
                    // ★ 转isize消灭usize下溢恐慌
                    let si = (i as isize) + (ki as isize) - 1;
                    let sj = (j as isize) + (kj as isize) - 1;
                    // ★ 无分支边界：掩码×安全索引
                    let si_ok = ((si >= 0) & (si < nx as isize)) as i32 as f64;
                    let sj_ok = ((sj >= 0) & (sj < ny as isize)) as i32 as f64;
                    let valid = si_ok * sj_ok;
                    let safe_si = si.max(0) as usize;
                    let safe_si = safe_si.min(nx - 1);
                    let safe_sj = sj.max(0) as usize;
                    let safe_sj = safe_sj.min(ny - 1);
                    let val = valid * field[safe_sj * nx + safe_si];
                    sum += val * kernel[kj * 3 + ki];
                }
            }
            result[j * nx + i] = sum;
        }
    }
    result
}

/// Sobel水平边缘检测核
pub fn sobel_x() -> [f64; 9] { [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0] }

/// Sobel垂直边缘检测核
pub fn sobel_y() -> [f64; 9] { [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0] }

/// 3x3均值模糊核
pub fn blur_box_3x3() -> [f64; 9] { [1.0/9.0; 9] }

/// 3x3锐化核
pub fn sharpen_3x3() -> [f64; 9] { [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0] }

/// 1D高斯核生成（归一化）
/// 修复：if sum > eps分支 → 掩码切换
pub fn gaussian_kernel_1d(sigma: f64, radius: usize) -> Vec<f64> {
    let safe_sigma = sigma.max(EPSILON_MACHINE);
    let s2 = safe_sigma * safe_sigma;
    let mut kernel = Vec::with_capacity(2 * radius + 1);
    let mut sum = 0.0;
    for i in -(radius as isize)..=(radius as isize) {
        let val = (-0.5 * (i as f64) * (i as f64) / s2).exp();
        kernel.push(val);
        sum += val;
    }
    // ★ 无分支归一化：sum太小时切换为均匀分布
    let valid = (sum > EPSILON_MACHINE) as i32 as f64;
    let safe_sum = sum.max(EPSILON_MACHINE);
    let uniform = 1.0 / (2 * radius + 1) as f64;
    for v in &mut kernel {
        *v = valid * (*v / safe_sum) + (1.0 - valid) * uniform;
    }
    kernel
}

/// 2D高斯核生成（归一化，行优先展开）
/// 修复：if sum > eps分支 → 掩码切换
pub fn gaussian_kernel_2d(sigma: f64, radius: usize) -> Vec<f64> {
    let safe_sigma = sigma.max(EPSILON_MACHINE);
    let s2 = 2.0 * safe_sigma * safe_sigma;
    let size = 2 * radius + 1;
    let mut kernel = Vec::with_capacity(size * size);
    let mut sum = 0.0;
    for j in -(radius as isize)..=(radius as isize) {
        for i in -(radius as isize)..=(radius as isize) {
            let r2 = (i as f64) * (i as f64) + (j as f64) * (j as f64);
            let val = (-r2 / s2).exp();
            kernel.push(val);
            sum += val;
        }
    }
    let valid = (sum > EPSILON_MACHINE) as i32 as f64;
    let safe_sum = sum.max(EPSILON_MACHINE);
    let uniform = 1.0 / (size * size) as f64;
    for v in &mut kernel {
        *v = valid * (*v / safe_sum) + (1.0 - valid) * uniform;
    }
    kernel
}
