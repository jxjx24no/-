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
// 物理本构常参字典 V1.0 (终极合订本)
// 业务代码绝不出现魔法数字，只许查表！
// ============================================================

// [01] 时空底线
pub const C_LIGHT: f64 = 299_792_458.0;
pub const G_EARTH: f64 = 9.80665;
pub const G_MOON: f64 = 1.625;
pub const G_JUPITER: f64 = 24.79;
pub const P_ATM: f64 = 101_325.0;
pub const KB: f64 = 1.380649e-23;
pub const PI: f64 = std::f64::consts::PI;           // 3.141592653589793
pub const TAU: f64 = std::f64::consts::TAU;         // 6.283185307179586
pub const SQRT2: f64 = std::f64::consts::SQRT_2;    // 1.4142135623730951
pub const SQRT3: f64 = 1.7320508075688772;          // √3
pub const GOLDEN_RATIO: f64 = 1.618033988749895;    // φ
pub const LN2: f64 = std::f64::consts::LN_2;       // 0.6931471805599453
pub const LN10: f64 = std::f64::consts::LN_10;     // 2.302585092994046
pub const E: f64 = std::f64::consts::E;            // 2.718281828459045
// [01] 更多天体重力
pub const G_MARS: f64 = 3.721;
pub const G_VENUS: f64 = 8.87;
pub const G_SUN: f64 = 274.0;

// [01] 基本物理常量
pub const STEFAN_BOLTZMANN: f64 = 5.670374419e-8;      // W/(m²·K⁴)
pub const AVOGADRO: f64 = 6.02214076e23;                // /mol
pub const R_GAS: f64 = 8.314462618;                     // J/(mol·K)
pub const PLANCK: f64 = 6.62607015e-34;                 // J·s
pub const ELEMENTARY_CHARGE: f64 = 1.602176634e-19;     // C
pub const FARADAY: f64 = 96485.33212;                   // C/mol
pub const PERMITTIVITY_VACUUM: f64 = 8.8541878128e-12;  // F/m
pub const PERMEABILITY_VACUUM: f64 = 1.25663706212e-6;  // H/m

// [01] 大气与热学
pub const SPEED_SOUND_AIR: f64 = 343.0;                 // m/s (20°C)
pub const MOLAR_MASS_AIR: f64 = 0.02897;                // kg/mol
pub const SPECIFIC_HEAT_AIR_CP: f64 = 1005.0;           // J/(kg·K)
pub const SPECIFIC_HEAT_WATER_CP: f64 = 4186.0;         // J/(kg·K)
pub const LATENT_HEAT_VAPORIZATION_WATER: f64 = 2.26e6; // J/kg
pub const THERMAL_CONDUCTIVITY_AIR: f64 = 0.026;        // W/(m·K)
pub const THERMAL_CONDUCTIVITY_WATER: f64 = 0.6;        // W/(m·K)
pub const TRIPLE_POINT_WATER: f64 = 273.16;             // K
pub const ABSOLUTE_ZERO_C: f64 = -273.15;               // °C

// [33] 优化器默认参数
pub const ADAM_BETA1: f64 = 0.9;
pub const ADAM_BETA2: f64 = 0.999;
pub const DEFAULT_LR: f64 = 0.001;
pub const LEAKY_RELU_ALPHA: f64 = 0.01;

// [34] 金融默认参数
pub const TRADING_DAYS_PER_YEAR: i64 = 252;
pub const RISK_FREE_RATE: f64 = 0.02;

// [21] 计算与数值底线
pub const EPSILON_MACHINE: f64 = 1e-10;
pub const CFL_SAFE: f64 = 0.45;
pub const CFL_NUMBER: f64 = 0.45;
pub const RELAXATION_FACTOR: f64 = 0.8;
pub const TOLERANCE_CONVERGE: f64 = 1e-8;

// [01] 存在感阈值
pub const CUTOFF_STRESS: f64 = 0.001;

// [22] 自由能与主动推理
pub const TEMPERATURE_EXPLORE: f64 = 1.0;
pub const PRECISION_WEIGHT: f64 = 1.0;
pub const KL_DIVERGENCE_CAP: f64 = 10.0;
pub const DISCOUNT_FUTURE: f64 = 0.95;

// [23] 闭环与抗饱和
pub const KP: f64 = 1.0;
pub const KI: f64 = 0.1;
pub const KD: f64 = 0.05;
pub const ANTI_WINDUP_LIMIT: f64 = 10.0;
pub const DERIVATIVE_FILTER: f64 = 0.1;

// [24] 几何与网格流形
pub const JACOBIAN_DETERMINANT: f64 = 1.0;
pub const CELL_VOLUME: f64 = 1.0;
pub const FACE_AREA: f64 = 1.0;
pub const ASPECT_RATIO: f64 = 1.0;

// [25] 信号滤波与阻尼
pub const TAU_CUTOFF: f64 = 0.1;
pub const ZETA_DAMPING: f64 = 0.7;

// [26] 误差度量
pub const HUBER_DELTA: f64 = 1.0;

// [27] 几何代数与反演映射
pub const INV_SQRT_MAGIC: f64 = 1.5;

// [28] 状态机抗震荡
pub const HYSTERESIS_BAND: f64 = 0.1;

// [29] 时间积分与演化
pub const DT: f64 = 0.001;

// [30] 随机涨落与热力学
pub const SIGMA_NOISE: f64 = 0.01;

// [31] 反停滞与热救援
pub const STAGNATION_THRESHOLD: f64 = 0.01;
pub const THERMAL_KICK_STRENGTH: f64 = 0.1;
pub const ANNEALING_COOLING_RATE: f64 = 0.995;
pub const ENTROPY_FLOOR: f64 = 1e-6;

// [32] 易错公式环境变量 — 写错就炸的血泪教训
pub const CFL_SAFE_CONVECTIVE: f64 = 0.45;        // 传导CFL上限，别改
pub const CFL_SAFE_DIFFUSIVE: f64 = 0.25;          // 扩散CFL上限，比传导更严！别混用！
pub const BOUSSINESQ_SIGN_YDOWN: f64 = -1.0;       // 屏幕y向下，浮力向上=负y方向
pub const PHASE_SHARPNESS: f64 = 0.5;              // 相变混合宽度标准值，别自己瞎调
pub const STAGNATION_CHECK_INTERVAL: i64 = 120;    // 反停滞检查间隔(帧/步)

// [35] 傅里叶与频谱
pub const FFT_MIN_SIZE: usize = 4;

// [36] 卡尔曼滤波
pub const KALMAN_PROCESS_NOISE: f64 = 1e-4;
pub const KALMAN_MEASUREMENT_NOISE: f64 = 1e-2;
pub const KALMAN_INITIAL_COVARIANCE: f64 = 1.0;

// [37] 统计与相关
pub const CORRELATION_FLOOR: f64 = 1e-10;
pub const VARIANCE_FLOOR: f64 = 1e-20;
pub const MIN_SAMPLES: u64 = 2;

// [38] 卷积与图像
pub const GAUSSIAN_SIGMA_DEFAULT: f64 = 1.0;
pub const GAUSSIAN_RADIUS_DEFAULT: usize = 2;
pub const SOBEL_SCALE: f64 = 1.0;


// [02] 流体本构查询
pub struct Fluid {
    pub name: &'static str,
    pub rho: f64,
    pub mu: f64,
    pub c0: f64,
    pub surface_tension: f64,
    pub alpha_thermal: f64,
    pub t_boil: f64,
}

impl Fluid {
    pub fn water() -> Self {
        Fluid {
            name: "water",
            rho: 998.0,
            mu: 0.001002,
            c0: 1480.0,
            surface_tension: 0.0728,
            alpha_thermal: 2.07e-4,
            t_boil: 373.15,
        }
    }
    pub fn steam() -> Self {
        Fluid {
            name: "steam",
            rho: 0.6,
            mu: 1.2e-5,
            c0: 404.0,
            surface_tension: 0.0,
            alpha_thermal: 3.0e-3,
            t_boil: 373.15,
        }
    }
    pub fn air() -> Self {
        Fluid {
            name: "air",
            rho: 1.225,
            mu: 1.81e-5,
            c0: 343.0,
            surface_tension: 0.0,
            alpha_thermal: 3.33e-3,
            t_boil: 78.0,
        }
    }
    pub fn honey() -> Self {
        Fluid {
            name: "honey",
            rho: 1420.0,
            mu: 2.0,
            c0: 2000.0,
            surface_tension: 0.05,
            alpha_thermal: 1.0e-4,
            t_boil: 500.0,
        }
    }
    pub fn magma() -> Self {
        Fluid {
            name: "magma",
            rho: 2600.0,
            mu: 100.0,
            c0: 5000.0,
            surface_tension: 0.35,
            alpha_thermal: 5.0e-5,
            t_boil: 1500.0,
        }
    }
    pub fn seawater() -> Self {
        Fluid { name: "seawater", rho: 1025.0, mu: 0.00108,
                c0: 1531.0, surface_tension: 0.074,
                alpha_thermal: 2.1e-4, t_boil: 373.75 }
    }
    pub fn oil() -> Self {
        Fluid { name: "oil", rho: 870.0, mu: 0.065,
                c0: 1400.0, surface_tension: 0.032,
                alpha_thermal: 7.0e-4, t_boil: 573.15 }
    }
    pub fn mercury() -> Self {
        Fluid { name: "mercury", rho: 13534.0, mu: 0.00155,
                c0: 1451.0, surface_tension: 0.487,
                alpha_thermal: 1.82e-4, t_boil: 630.15 }
    }
    pub fn blood() -> Self {
        Fluid { name: "blood", rho: 1060.0, mu: 0.004,
                c0: 1570.0, surface_tension: 0.056,
                alpha_thermal: 3.3e-4, t_boil: 373.15 }
    }
    pub fn ethanol() -> Self {
        Fluid { name: "ethanol", rho: 789.0, mu: 0.00109,
                c0: 1144.0, surface_tension: 0.022,
                alpha_thermal: 1.1e-3, t_boil: 351.55 }
    }

    pub fn nu(&self) -> f64 { self.mu / self.rho.max(EPSILON_MACHINE) }
    pub fn impedance(&self) -> f64 { self.rho * self.c0 }
}
