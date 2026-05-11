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
// 傅里叶变换 — 信号处理/通信/音频/振动的根基
// 全部用 mask_one 消灭 if 分支
// ============================================================
use crate::constitute::EPSILON_MACHINE;
use crate::ops;

/// 离散傅里叶变换 (DFT)，直接法 O(N²)
pub fn dft(signal: &[f64]) -> Vec<(f64, f64)> {
    let n = signal.len();
    if n == 0 { return vec![]; }
    let n_f = n as f64;
    let mut result = Vec::with_capacity(n);
    for k in 0..n {
        let mut re = 0.0;
        let mut im = 0.0;
        for (t, &x) in signal.iter().enumerate() {
            let angle = -std::f64::consts::TAU * (k as f64) * (t as f64) / n_f;
            re += x * angle.cos();
            im += x * angle.sin();
        }
        result.push((re, im));
    }
    result
}

/// Cooley-Tukey radix-2 FFT，O(N log N)
pub fn fft_radix2(signal: &[f64]) -> Vec<(f64, f64)> {
    let n = signal.len();
    if n == 0 || !is_power_of_2(n) { return vec![]; }
    let bits = log2_ceil(n);
    let mut x: Vec<(f64, f64)> = signal.iter().map(|&v| (v, 0.0)).collect();
    for i in 0..n {
        let j = bit_reverse(i, bits);
        if i < j { let tmp = x[i]; x[i] = x[j]; x[j] = tmp; }
    }
    let mut size = 2;
    while size <= n {
        let halfsize = size / 2;
        let angle_step = -std::f64::consts::TAU / (size as f64);
        for i in (0..n).step_by(size) {
            for k in 0..halfsize {
                let angle = angle_step * (k as f64);
                let (wr, wi) = (angle.cos(), angle.sin());
                let (ar, ai) = x[i + k];
                let (br, bi) = x[i + k + halfsize];
                let tr = wr * br - wi * bi;
                let ti = wr * bi + wi * br;
                x[i + k]             = (ar + tr, ai + ti);
                x[i + k + halfsize]  = (ar - tr, ai - ti);
            }
        }
        size *= 2;
    }
    x
}

/// Goertzel算法：单频点DFT，O(N)
/// 无分支：n==0或sample_rate<=0时掩码归零
pub fn goertzel(signal: &[f64], target_freq: f64, sample_rate: f64) -> (f64, f64) {
    let n = signal.len();
    let valid = ops::mask_one((n > 0) & (sample_rate > 0.0));
    let k = ((n as f64) * target_freq / sample_rate.max(EPSILON_MACHINE)).round();
    let w = std::f64::consts::TAU * k / (n.max(1) as f64);
    let coeff = 2.0 * w.cos();
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for &x in signal {
        let s0 = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let re = s1 - s2 * w.cos();
    let im = s2 * w.sin();
    (valid * re, valid * im)
}

/// 功率谱密度
pub fn power_spectrum(spectrum: &[(f64, f64)]) -> Vec<f64> {
    spectrum.iter().map(|(re, im)| re*re + im*im).collect()
}

/// 频率分辨率
pub fn freq_resolution(sample_rate: f64, n: usize) -> f64 {
    sample_rate / ((n.max(1) as f64) + EPSILON_MACHINE)
}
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


/// 从频谱索引算频率
pub fn freq_from_bin(bin: usize, sample_rate: f64, n: usize) -> f64 {
    (bin as f64) * sample_rate / ((n.max(1) as f64) + EPSILON_MACHINE)
}

fn is_power_of_2(n: usize) -> bool { n > 0 && (n & (n - 1)) == 0 }

fn log2_ceil(n: usize) -> u32 {
    let mut bits = 0;
    let mut m = n - 1;
    while m > 0 { m >>= 1; bits += 1; }
    bits
}

fn bit_reverse(x: usize, bits: u32) -> usize {
    let mut result = 0;
    let mut val = x;
    for _ in 0..bits { result = (result << 1) | (val & 1); val >>= 1; }
    result
}
