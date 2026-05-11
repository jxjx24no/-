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
// 无分支连续映射算子核武库
// 替代一切 if-else 截断，消灭数值爆炸与高频噪声！
// ============================================================
use crate::constitute::{CFL_SAFE_CONVECTIVE, CFL_SAFE_DIFFUSIVE, EPSILON_MACHINE, PI, TAU, ENTROPY_FLOOR};

// ============================================================
// 第一层：数值安全 — 防NaN/Inf，一切的地基
// ============================================================

/// 正则化安全除法，连续过渡绝不除零
pub fn safe_div(a: f64, b: f64, eps: f64) -> f64 {
    let s = b.signum();
    a / (b + eps * s + eps * (1.0 - s * s))
}

/// 安全求逆：1 / (x + eps*sign(x))
/// 终结 1.0/x 在x=0处爆炸
pub fn safe_inv(x: f64) -> f64 {
    let s = x.signum();
    1.0 / (x + EPSILON_MACHINE * s + EPSILON_MACHINE * (1.0 - s * s))
}

/// 安全逆平方根：1 / sqrt(x + eps)
/// 终结 1.0/sqrt(x) 在x=0处爆炸
pub fn safe_inv_sqrt(x: f64) -> f64 {
    1.0 / (x.max(0.0) + EPSILON_MACHINE).sqrt()
}

/// 安全开方：负数→0，终结负数开方NaN
pub fn safe_sqrt(x: f64) -> f64 {
    x.max(0.0).sqrt()
}

/// 安全反余弦：clamp到[-1,1]再acos，终结值域越界NaN
pub fn safe_acos(x: f64) -> f64 {
    x.max(-1.0).min(1.0).acos()
}

/// 安全反正弦：clamp到[-1,1]再asin，终结值域越界NaN
pub fn safe_asin(x: f64) -> f64 {
    x.max(-1.0).min(1.0).asin()
}

/// 安全自然对数：x≤0时返回ln(eps)，终结ln(负数)NaN
/// 信息熵/似然/分贝/MSE/对数尺度，每次都忘x≤0保护
pub fn safe_log(x: f64) -> f64 {
    x.max(EPSILON_MACHINE).ln()
}

/// 安全2底对数：信息论基础，log2(0)=-Inf
pub fn safe_log2(x: f64) -> f64 {
    x.max(EPSILON_MACHINE).log2()
}

/// 安全10底对数：工程/分贝/pH，log10(0)=-Inf
pub fn safe_log10(x: f64) -> f64 {
    x.max(EPSILON_MACHINE).log10()
}

/// 安全幂运算：负数底取绝对值计算，终结(-2)^1.5=NaN
/// 物理公式里r^1.5、V^0.4到处都是，手写几乎不考虑base<0
/// 无分支版：直接取绝对值，消灭if base>=0
pub fn safe_pow(base: f64, exp: f64) -> f64 {
    base.abs().max(EPSILON_MACHINE).powf(exp)
}

/// 安全指数：限制输入≤700，终结exp(710)=Inf
/// softmax/高斯/玻尔兹曼分布/概率模型必炸点
pub fn safe_exp(x: f64) -> f64 {
    x.min(700.0).exp()
}

/// 安全正切：极点处返回大有限值，终结tan(π/2)=Inf
/// 无分支版：用is_finite掩码切换，消灭if !raw.is_finite
pub fn safe_tan(x: f64) -> f64 {
    let raw = x.tan();
    // 有限值：保留原位；NaN/Inf：清零为+0.0
    let is_fin = raw.is_finite() as i64;
    let fin_mask = (0i64.wrapping_sub(is_fin)) as u64;  // 0或0xFFFFFFFFFFFFFFFF
    let safe_finite = f64::from_bits(raw.to_bits() & fin_mask);
    // Inf时返回大有限值（NaN已经被清零，不影响）
    let is_inf = raw.is_infinite() as i32 as f64;
    let sin_sign = x.sin().signum();  // 用sin符号确定极点方向
    let large_val = 1e10 * sin_sign;
    is_inf * large_val + (1.0 - is_inf) * safe_finite
}

/// NaN/Inf→0。处理脏数据/物理场的最后一道防线
/// 比is_finite更进一步：不仅检测，还修复
pub fn nan_to_zero(x: f64) -> f64 {
    let is_fin = x.is_finite() as i64;
    let mask = (0i64.wrapping_sub(is_fin)) as u64;  // 有限→全1, 非有限→全0
    f64::from_bits(x.to_bits() & mask)               // NaN/Inf位 & 0 = +0.0
}

/// 有限性检查：排除Inf和NaN
pub fn is_finite(x: f64) -> bool {
    x.is_finite()
}

// ============================================================
// 第二层：基础运算 — 算术/限制/比较
// ============================================================

/// 硬限制：x限制在[lo,hi]。比soft_clamp更基础
/// Rust要写x.max(lo).min(hi)两行，每次都忘顺序
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    x.max(lo).min(hi)
}

/// 归一化限制：x限制在[0,1]。= clamp(x, 0, 1)
/// shader/概率/归一化最常见操作，没有之一
pub fn saturate(x: f64) -> f64 {
    x.max(0.0).min(1.0)
}

/// 线性插值：a + t*(b-a)
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + t * (b - a)
}

/// 逆线性插值：求t使lerp(a,b,t)=x。自动除零保护
pub fn inverse_lerp(a: f64, b: f64, x: f64) -> f64 {
    safe_div(x - a, b - a, EPSILON_MACHINE)
}

/// 值域映射：把x从[lo_in,hi_in]映射到[lo_out,hi_out]
/// 终结每次手写5行还搞反lo/hi
pub fn remap(x: f64, lo_in: f64, hi_in: f64, lo_out: f64, hi_out: f64) -> f64 {
    lerp(lo_out, hi_out, inverse_lerp(lo_in, hi_in, x))
}

/// 浮点近似相等：|a-b| < eps
pub fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() < eps
}

// ============================================================
// 第三层：插值与平滑
// ============================================================

/// 多项式极度平滑过渡，两端导数为零（3次）
pub fn smoothstep(t: f64) -> f64 {
    let t = t.max(0.0).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 5次平滑过渡，两端一阶二阶导均为零
/// 比smoothstep更丝滑，动画/相机/物理过渡首选
pub fn smootherstep(t: f64) -> f64 {
    let t = t.max(0.0).min(1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 平滑阶梯的反函数，重塑梯度
pub fn inverse_smoothstep(x: f64) -> f64 {
    0.5 - (safe_asin(1.0 - 2.0 * x) / 3.0).sin()
}

/// 多项式连续最小值。k越小越接近硬min，k越大越平滑
/// 终结SDF/场叠加处的尖角不连续
pub fn smooth_min(a: f64, b: f64, k: f64) -> f64 {
    let k = k.max(1e-10);
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// 多项式连续最大值 = -smooth_min(-a, -b, k)
pub fn smooth_max(a: f64, b: f64, k: f64) -> f64 {
    -smooth_min(-a, -b, k)
}

/// 双边平滑钳制
pub fn soft_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo).max(EPSILON_MACHINE);
    mid + half * ((x - mid) / half).tanh()
}

// ============================================================
// 第四层：振幅防爆
// ============================================================

/// tanh渐近线压缩，永远逼近极限但绝不爆炸。替代 if u > MAX
pub fn tanh_compress(x: f64, a_max: f64) -> f64 {
    let a_max = a_max.max(EPSILON_MACHINE);
    a_max * (x / a_max).tanh()
}

/// softsign压缩，对付tanh饱和死锁，导数衰减更快
pub fn softsign_compress(x: f64, a_max: f64) -> f64 {
    let a_max = a_max.max(EPSILON_MACHINE);
    let t = x / a_max;
    a_max * t / (1.0 + t.abs())
}

// ============================================================
// 第五层：相变与阈值
// ============================================================

/// 薛定谔混合态，返回0.0~1.0。替代 if T > T_boil
pub fn phase_mix(x: f64, threshold: f64, sharpness: f64) -> f64 {
    0.5 + 0.5 * (sharpness * (x - threshold)).tanh()
}

/// 直接输出相变混合物性值
pub fn phase_blend(
    x: f64,
    threshold: f64,
    sharpness: f64,
    val_below: f64,
    val_above: f64,
) -> f64 {
    let m = phase_mix(x, threshold, sharpness);
    val_below * (1.0 - m) + val_above * m
}

/// 生硬开关的连续替代
pub fn sigmoid(x: f64, threshold: f64, sharpness: f64) -> f64 {
    1.0 / (1.0 + safe_exp(-sharpness * (x - threshold))) // ✅ 彻底消灭 Inf 中间态
}

// ============================================================
// 第六层：逻辑与掩码
// ============================================================

/// 提取正向通量。替代 max(0, x)
pub fn positive_flux(x: f64) -> f64 {
    0.5 * (x + x.abs())
}

/// 提取负向通量。替代 max(0, -x)
pub fn negative_flux(x: f64) -> f64 {
    0.5 * (x - x.abs())
}

/// 条件为真时归零（抹除物理存在）
/// 无分支版：用bool->f64自动转0.0/1.0
pub fn mask_zero(condition: bool) -> f64 {
    1.0 - condition as i32 as f64
}

/// 条件为真时为1
/// 无分支版：用bool->f64自动转0.0/1.0
pub fn mask_one(condition: bool) -> f64 {
    condition as i32 as f64
}

// ============================================================
// 第七层：角度工具
// ============================================================

/// 角度归一化到[-π, π]。无分支，用rem_euclid+floor
pub fn wrap_angle(x: f64) -> f64 {
    let r = x.rem_euclid(TAU);
    r - TAU * (r / PI).floor()
}

/// 度→弧度
pub fn deg_to_rad(d: f64) -> f64 {
    d * PI / 180.0
}

/// 弧度→度
pub fn rad_to_deg(r: f64) -> f64 {
    r * 180.0 / PI
}

// ============================================================
// 第八层：周期与取整
// ============================================================

/// 取小数部分：x - floor(x)。shader/动画/纹理坐标到处用
pub fn fract(x: f64) -> f64 {
    x - x.floor()
}

/// 始终正的模：x rem_euclid y。终结跨语言%负数行为不一致
pub fn mod_positive(x: f64, y: f64) -> f64 {
    x.rem_euclid(y.max(EPSILON_MACHINE))
}

// ============================================================
// 第九层：阻力
// ============================================================

/// 连续平方阻力，自动包含方向。替代 if v>0 k*v^2
pub fn quadratic_drag(v: f64, k: f64) -> f64 {
    k * v * v.abs()
}

// ============================================================
// 第十层：死区
// ============================================================

/// 平滑死区
/// 无分支版：用band.max(eps)消灭if band<=0
pub fn smooth_deadzone(x: f64, band: f64) -> f64 {
    let safe_band = band.max(EPSILON_MACHINE);
    let t = (x.abs() / safe_band).min(1.0);
    x.abs() * smoothstep(t) * x.signum()
}

// ============================================================
// 第十一层：时间积分与随机
// ============================================================

/// 辛欧拉积分，保能量不飘逸
pub fn symplectic_euler(
    pos: f64, vel: f64, force: f64, dt: f64, damping: f64,
) -> (f64, f64) {
    let new_vel = vel + force * dt;
    // ★ safe_exp防爆：-damping*dt很大正时返回exp(700)而非Inf
    // 0 * exp(700) = 0 ✓ 不再NaN
    let damped_vel = new_vel * safe_exp(-damping * dt);
    (pos + damped_vel * dt, damped_vel)
}

/// 布朗运动/热涨落注入
pub fn wiener_step(current: f64, sigma: f64, dt: f64, rand_normal: f64) -> f64 {
    current + sigma * dt.max(0.0).sqrt() * rand_normal
}

// ============================================================
// 第十二层：反停滞与热救援
// ============================================================

/// 自适应噪声强度：方差低于阈值时自动增强扰动
pub fn adaptive_sigma(variance: f64, base_sigma: f64, threshold: f64, kick: f64) -> f64 {
    let ratio = variance / threshold.max(1e-15);
    let alarm = 1.0 - smoothstep(ratio);
    base_sigma + kick * alarm
}

/// 模拟退火温度调度：指数衰减
/// 卡平衡修复：cooling_rate>=1.0时永远不冷却！
/// 强制clamp到 (0, 1-ENTROPY_FLOOR]，保证最终收敛
pub fn annealing_temperature(step: i64, initial_temp: f64, cooling_rate: f64) -> f64 {
    // ★ 卡平衡：cooling_rate >= 1.0 → 永不冷却 → 卡在探索态！
    // 强制上限：1.0 - ENTROPY_FLOOR = 0.999999，保证指数衰减
    let safe_cooling = cooling_rate.max(EPSILON_MACHINE).min(1.0 - ENTROPY_FLOOR);
    initial_temp * safe_cooling.powi(step as i32)
}

/// 停滞救援脉冲：方差过低时注入随机扰动
pub fn stagnation_kick(
    variance: f64,
    threshold: f64,
    strength: f64,
    rand_normal: f64,
) -> f64 {
    let ratio = variance / threshold.max(1e-15);
    let alarm = 1.0 - smoothstep(ratio);
    strength * alarm * rand_normal
}

// ============================================================
// 第十三层：易错公式防护
// ============================================================

/// 安全对流CFL步长：CFL_SAFE_CONVECTIVE * dx / (c + eps)
/// 终结手写 dt = 0.001 随缘爆炸
/// 修复：c=0时signum=0导致除零，改用abs().max(eps)
pub fn safe_dt_convection(c: f64, dx: f64) -> f64 {
    CFL_SAFE_CONVECTIVE * dx / c.abs().max(EPSILON_MACHINE)
}

/// 安全扩散CFL步长：CFL_SAFE_DIFFUSIVE * dx^2 / (nu + eps)
/// 扩散比对流更严，dx^2衰减极快
/// 修复：nu=0时signum=0导致除零，改用abs().max(eps)
pub fn safe_dt_diffusion(nu: f64, dx: f64) -> f64 {
    CFL_SAFE_DIFFUSIVE * dx * dx / nu.abs().max(EPSILON_MACHINE)
}

/// 一维扩散中心差分：(u_left - 2*u_mid + u_right) / dx^2
/// 终结两种经典错误：(1)写成1阶导 (2)忘除dx^2
pub fn diffusion_1d(u_left: f64, u_mid: f64, u_right: f64, dx: f64) -> f64 {
    (u_left - 2.0 * u_mid + u_right) / (dx * dx + EPSILON_MACHINE)
}

/// 二维拉普拉斯中心差分
/// 终结差分方向搞反、dx/dy混用
pub fn laplacian_2d(
    u_ij: f64,
    u_ip: f64,
    u_im: f64,
    u_jp: f64,
    u_jm: f64,
    dx: f64,
    dy: f64,
) -> f64 {
    let d2x = (u_ip - 2.0 * u_ij + u_im) / (dx * dx + EPSILON_MACHINE);
    let d2y = (u_jp - 2.0 * u_ij + u_jm) / (dy * dy + EPSILON_MACHINE);
    d2x + d2y
}

/// Boussinesq浮力(屏幕坐标y向下)
/// 自动包含负号：热→轻→浮力向上=负y方向
/// 终结浮力方向搞反导致热下沉冷上升
pub fn boussinesq_ydown(g: f64, alpha: f64, t_local: f64, t_ref: f64) -> f64 {
    -g * alpha * (t_local - t_ref)
}
