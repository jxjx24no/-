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
// 高级插值 — 动画/相机/路径/字体/数据可视化
// Hermite/Catmull-Rom/Bézier系数每次都要翻书
// ============================================================

/// 三次Hermite插值
/// 给定两端点值(p0,p1)和切线(m0,m1)，插值t∈[0,1]
/// 动画关键帧/相机路径/曲线编辑器必备
pub fn cubic_hermite(t: f64, p0: f64, p1: f64, m0: f64, m1: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 =  2.0*t3 - 3.0*t2 + 1.0;
    let h10 =    t3 - 2.0*t2 + t;
    let h01 = -2.0*t3 + 3.0*t2;
    let h11 =    t3 -   t2;
    h00*p0 + h10*m0 + h01*p1 + h11*m1
}

/// Catmull-Rom样条插值
/// 给定4个控制点(p_prev, p0, p1, p_next)，插值t∈[0,1]在p0-p1段
/// 游戏路径/动画轨迹/字体渲染/数据平滑
/// 终结每次翻Wiki查4x4矩阵
pub fn catmull_rom(t: f64, p_prev: f64, p0: f64, p1: f64, p_next: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * (
        (2.0 * p0) +
        (-p_prev + p1) * t +
        (2.0*p_prev - 5.0*p0 + 4.0*p1 - p_next) * t2 +
        (-p_prev + 3.0*p0 - 3.0*p1 + p_next) * t3
    )
}

/// 二次Bézier曲线: (1-t)²p0 + 2(1-t)t·p1 + t²p2
/// UI动画/矢量图形/字体轮廓
pub fn bezier_quadratic(t: f64, p0: f64, p1: f64, p2: f64) -> f64 {
    let s = 1.0 - t;
    s*s*p0 + 2.0*s*t*p1 + t*t*p2
}

/// 三次Bézier曲线: (1-t)³p0 + 3(1-t)²t·p1 + 3(1-t)t²·p2 + t³p3
/// 设计软件/CSS动画/字体/路径规划
pub fn bezier_cubic(t: f64, p0: f64, p1: f64, p2: f64, p3: f64) -> f64 {
    let s = 1.0 - t;
    s*s*s*p0 + 3.0*s*s*t*p1 + 3.0*s*t*t*p2 + t*t*t*p3
}
