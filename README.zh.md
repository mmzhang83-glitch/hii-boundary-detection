# boundary_detection

HII 区（电离氢区）边界自动检测与不确定性估计。

基于 **极坐标变换 + Sobel 梯度 + Viterbi 动态规划 + 稳定边界扫描 + 显著性门限 + Bootstrap 众数族** 的全流程算法，支持圆形和椭圆先验边界检测，包含完整的真实数据 pipeline（星表查询 → 图像下载 → 点源去除 → 检测 → HTML 报告）。

输出给出逐角边界 `r(θ)`，以及两个独立的 1σ 不确定度：`σ_tot`（全部有效 bootstrap 迭代相对报告边界的 RMS 偏差）与 `σ_f`（最大形状族内部的 std）；后者配合 `mode_share`（众数族占比）判断该边界对噪声重采样是否稳定。

---

## 安装

### 从 GitHub 安装

```bash
# 仅安装库：只把 boundary_detection 装进 site-packages，不含测试脚本
pip install git+https://github.com/mmzhang83-glitch/hii-boundary-detection.git

# 库 + 随包测试脚本与图像（要跑论文测试必须用这种方式）
git clone https://github.com/mmzhang83-glitch/hii-boundary-detection.git
cd hii-boundary-detection
pip install .
```

`pip install git+…` 只安装库，`test/` 下的脚本与十三张随包图像只在 clone 里才有。
下面的测试命令都要在克隆出来的仓库根目录执行。

#### 验证安装

```bash
python -c "from boundary_detection import detect_hii_boundary; print('导入成功')"
```

#### 运行测试

测试都是 `test/` 下的普通脚本，请在克隆出来的仓库根目录下按路径运行
（`test` 与 Python 标准库同名，`python -m test.…` 不可用）：

```bash
# 28 个合成 case（论文 Table 3/4）
python test/run_test_plan.py

# 13 个真实目标，离线，用包内图像（论文 Table 6）
python test/run_test_plan_real.py

# 端到端冒烟：2 个合成模型 + 1 个真实目标
python test/quick_test.py
python test/quick_test.py --skip-real     # 只跑合成部分
```

`test/run_test_plan_real.py` 默认使用 `test/test_data/certify13/` 里自带的 13 套
斯皮策 GLIMPSE 8 µm 图（已降采样，16 MB，每个目标一张 clean 图 + 一张噪声图），
不需要联网、也不需要做预处理。完整的"下载 → 预处理 → 检测"流程仍然保留：

```bash
python test/run_test_plan_real.py --download
```

包内路线复现的是论文 Table 6 的证认数值；完整流程会从 IRSA 下载同一批 mosaic，
自行重新生成 clean 图。

#### 复现论文表格

两套测试都用 `test/test_config*.yaml` 里的 `seed: 43` 与 `bootstrap_n: 100`，
论文数字就是这组参数产出的。实测（Apple M4，14 核，10 个 bootstrap 进程）：
合成套件约 63 分钟，真实目标约 32 分钟。

```bash
# Table 3/4 —— 28 个合成 case（论文的 4 个模型 × 7 个场景）
python test/run_test_plan.py --model Sigmoid --bootstrap-n 100
python test/run_test_plan.py --model Gaussian --bootstrap-n 100

# Table 6 —— 13 个真实目标，离线（默认 bootstrap 100）
python test/run_test_plan_real.py
# 或等价的独立驱动：
python test/certify_13.py --out certify13_out
# → certify13_out/certify_13_results.csv、certify13_out/table6_rows.tex

# 单个目标的快速抽查
python test/certify_13.py --only N3 --n-bootstrap 20 --out /tmp/quick
```

`certify_13.py` 支持 `--sources`、`--data-dir`、`--config`、`--out`、
`--n-bootstrap`、`--rmax-scale`、`--only`、`--no-plots`。每个目标会写
`<out>/<T>/<T>_result.h5`、overlay PNG、pipeline PNG 与 `summary.json`；
跑完输出 Table 6 的 CSV 与可直接粘贴的 LaTeX 行。

依赖：`numpy>=1.24,<2` `scipy` `matplotlib` `astropy` `pyyaml` `scikit-image` `astroquery` `watroo`
Python ≥ 3.10

---

## 快速开始

```python
from boundary_detection import detect_hii_boundary

result = detect_hii_boundary(data, xc=150, yc=150, rmax=80)

result["boundary_radii"]             # (360,) 逐角边界半径
result["boundary_uncertainty"]       # (360,) σ_tot
result["boundary_uncertainty_mode"]  # (360,) σ_f（配合 mode_share 读）
result["mode_share"]                 # 众数族占比，<0.5 表示边界不唯一
result["boundary_x"], result["boundary_y"]
```

带误差图时（真实数据必须给，否则显著性门限无法启用）：

```python
result = detect_hii_boundary(data, xc=xc, yc=yc, rmax=rmax, error_map=sigma_map)
```

---

## 算法详解

### 整体流程

代码里是一条八环流水线，下面每一节对应一个环节（括号内是主要实现文件）：

```
输入: data + (xc, yc) + rmax
  │
  ▼
[1] 极坐标变换 ────────── manual_polar_transform            (extract_circle_boundary.py)
  │                        直角坐标 → (r, θ) 网格，ROI 取 r ∈ [rmin, rmax]
  ▼
[2] 平滑 ──────────────── gaussian_filter1d（径向 mirror，角向 wrap）
  ▼
[3] 分数与 cost map ───── Sobel(axis=0) → 误差加权 → 角向 SNR / 梯度平滑
  │                        → score = dv² / Δr → 归一化 u → cost = 1 − u
  │                        → 符号一致性惩罚 β·(1 − coherence)
  ▼
[4] DP 最优路径 ───────── Viterbi + 闭合 padding            (find_boundary_dp.py)
  │                        平滑权重 α 由 L-curve 自动选
  ▼
[5] 稳定区扫描 ────────── 遍历 rmin，找边界不变的区间        (find_stable_boundary_by_scan.py)
  ▼
[6] 显著性门限 ────────── f_sig ≥ 0.85 且 SNR_consist ≥ 10   (boundary_significance.py)
  ▼
[7] 方案 D 仲裁 ───────── 四项加权 0.2/0.2/0.2/0.4 选最优稳定区
  ▼
[8] Bootstrap 众数族 ──── 形状空间 mean-shift 找众数族       (bootstrap_boundary.py)
  │                        输出 r(θ)、族占比、σ_tot / σ_f
  ▼
输出: boundary_radii, boundary_x/y, boundary_uncertainty(σ_tot),
      boundary_uncertainty_mode(σ_f), mode_share, n_modes, rmin_final, ...
```

### 第一步：极坐标变换

**数学原理**

以 `(xc, yc)` 为原点，把 ROI 变换到 `(r, θ)` 网格：

```
x = xc + r·cos θ
y = yc + r·sin θ        r ∈ [rmin, rmax]，θ 取 360 个角度
```

**实现方法**

`manual_polar_transform()` 用三角函数映射 + `scipy.ndimage.map_coordinates`
双线性插值，采样数 `Nr = ceil(rmax) + 1`、`Nθ = 360`，输出 `(Nr, 360)`。

内部搜索半径 `rmin` 不是固定值：外层扫描给出 `rmin_scale`，实际取
`rmin = rmax / rmin_scale`，ROI 从 `r_min_idx = floor(rmin)` 行开始。
椭圆模式下改用 `f_min = 1/rmin_scale` 把比例映射到椭圆坐标。

若调用方传入预先算好的极坐标图（缓存），会先校验行数是否与 `rmax` 匹配，
不匹配则报错而不是静默错位。

**Python 包**：`scipy.ndimage.map_coordinates`

### 第二步：平滑

**数学原理**

两步一维高斯，分别作用在不同的轴上：

```
I_r(r, θ) = G_σr * I(r, θ)        沿 r（axis=0），σ_r = smoothing_fwhm / 2.355
I_s(r, θ) = G_σθ * I_r(r, θ)      沿 θ（axis=1），σ_θ = cost_map_smoothing_sigma / 2.355
```

**实现方法**

`scipy.ndimage.gaussian_filter1d`：径向用 `mode='mirror'`（避免 rmin/rmax 处的边界伪影），
角向用 `mode='wrap'`（360° 周期）。任一参数为 0 则跳过对应的平滑。

随包 config 的生效值：`smoothing_fwhm = 2.0 px`、`cost_map_smoothing_sigma = 5.0 px`。

**Python 包**：`scipy.ndimage.gaussian_filter1d`

### 第三步：梯度分数与 cost map

#### 3a. 径向 Sobel

**数学原理**

径向 Sobel 核（`·1/8` 归一化）给出跨两个像素的差分：

```
[-1, 0, 1]
[-2, 0, 2] · 1/8
[-1, 0, 1]
```

**实现方法**

```python
dv_raw = scipy.ndimage.sobel(polar_smooth, axis=0, mode='mirror')
```

`mode='mirror'` 在径向两端镜像填充。因为差分跨 2 px，后面统一用
`pixel_dr = 2.0` 把梯度折算到单位像素距离。

**Python 包**：`scipy.ndimage.sobel`

#### 3b. 误差加权

有 `error_map` 时，先将误差图用同一个 `manual_polar_transform` 映射到极坐标，
再对梯度加权：

```
w(r, θ)  = 1 / (σ²(r, θ) + 1e-8)
dv(r, θ) = dv_raw(r, θ) · w(r, θ)
```

高噪声像素的梯度被抑制。无 `error_map` 时跳过（`w = 1`）。

#### 3c. 梯度角度平滑（可选）

`gradient_smoothing_sigma > 0` 时，Sobel 之后沿角向再做一次高斯平滑
（`mode='wrap'`，σ = 参数值 / 2.355），减小相邻角度之间的梯度跳变。
随包 config 默认 `0.0`（关闭）。

#### 3d. 角度 SNR 加权（可选）

`angular_snr_weighting = true` 时，用信号与高频残差的比值调制梯度：

```
I_mean(θ) = 沿角向平滑的 I_s
noise(θ)  = 沿角向平滑的 |I_s − I_mean|
SNR(θ)    = |dv| / (noise + 1e-10)
w         = SNR² / (1 + SNR²)
dv        = dv · w
```

`w` 在强结构处趋近 1、纯噪声处趋近 0。随包 config 默认关闭。

**Python 包**：`scipy.ndimage.gaussian_filter1d`

#### 3e. 梯度符号一致性惩罚

**数学原理**

真实壳层边缘的径向梯度符号在相邻角度上一致，噪声区的符号随机。构造一致性惩罚：

```
s(θ)      = sign(dv)                 detect_rising_edge = false 时取相反号
coherence = |gaussian_filter1d(s, σ = coherence_sigma, axis=1, mode='wrap')|
penalty   = β · (1 − coherence)
cost     += penalty
```

`β = coherence_penalty_weight`（随包 config 0.5，函数内置默认 0.0），
`coherence_sigma = 3.0`。实现用角向 `gaussian_filter1d` 平滑符号图，
而不是滑动窗口，因此对 360° 边界天然周期、代价也低。

#### 3f. Score 与 Cost

**数学原理**

```
pixel_dr = 2.0
score(r, θ) = dv(r, θ)² / pixel_dr        仅当 dv 与 detect_rising_edge 一致
score(r, θ) = 0                           其它（不参与归一化）

u(r, θ) = (log score − min log score) / (max log score − min log score)   # cost_normalization = log
u(r, θ) = rank(score) / (N_v − 1)                                          # cost_normalization = rank（默认）

cost(r, θ) = (1 − u(r, θ)) + 1e-6         dv 符合上升沿
cost(r, θ) = 1.1                          dv 不符合
```

其中 `N_v` 是满足上升沿条件的像素数。

- `score ∝ dv²` 强化强梯度、压低弱梯度；除以 `pixel_dr` 折算到单位像素距离。
- 不符合 `detect_rising_edge` 的像素不进排序，直接拿固定惩罚 `1.1`
  —— 它大于数据项上界 `1 + 1e-6`，所以路径不会主动穿过去。
- **`rank`（默认，论文口径）**：`u` 是分数在有效像素中的秩百分位，最高分 `u = 1`、
  最低分 `u = 0`。这样少数极亮像素不会把刻度撑满，弱边不会被压成同一档。
- **`log`（v1 口径，仅为复现旧结果保留）**：在 `log score` 上做 min-max，压缩动态范围。
- `cost_normalization` 的默认值写在随包 config 里（`rank`）；`detect_hii_boundary`
  的函数签名默认是 `log`，显式传参时以传入值为准。

**Python 包**：`numpy`

### 第四步：DP 最优路径

**数学原理**

在 cost map `C(r, θ)`（尺寸 `Nr × 360`）上找一条闭合路径 `p(θ)`：

```
minimize  Σ_θ C(p(θ), θ) + α · Σ_θ (p(θ) − p(θ−1))²
```

第一项是数据项（路径上的 cost 之和），第二项是平滑项（相邻角度半径跳变的平方）。

**Viterbi 递推**

每个角度是一个阶段、每个候选半径是一个状态，转移代价 `α·(i−k)²`：

```
dp[θ][i] = C(i, θ) + min_k { dp[θ−1][k] + α·(i−k)² }
```

`Nr² · Nθ` 次转移即可得到全局最优，回溯得到完整路径。

**闭合处理**：在角向左右各补半个周期（`pad = Nθ // 2`）后再求解，让 `p(359)`
能平滑接回 `p(0)`，算完裁掉 padding 取中间 `Nθ` 段。

**Python 包**：`numpy`

#### 4a. L-curve 自动 Penalty

平滑权重 α 无法先验确定，用 L-curve 自动选择：

1. 在 `α ∈ np.logspace(-6, 2, 30)` 上各跑一次 DP，记录
   - fidelity = 路径上 cost 的均值
   - roughness = 相邻半径差的平方和
2. 截断两端：去掉 roughness 相对变化 < 1% 的平坦尾段，以及开头剧烈变化的前段
3. 对 `(log fidelity, log roughness)` 各自做 min-max 归一化，取**离首尾两点连线
   最远**的那个点（几何意义上的 L 形拐点，不是曲率最大点）
4. 用该点的 α 重跑一次 DP 得到最终边界

有效点少于 3 个时退回 `logspace` 的中值。全部 roughness 为 0（完全平坦）时取最小 α。

**Python 包**：`numpy`

### 第五步：稳定边界扫描

**动机**

DP 需要 `rmin`（内部屏蔽半径）。`rmin` 太小，中心噪声会干扰；太大，真边界被屏蔽。
但存在一段 `[rmin_start, rmax_limit]`，在其中改变 `rmin` 检测到的边界基本不动 ——
这段就是"稳定区"。

**实现**

1. 采样范围：`rmin_start = max(rmax × rmin_start_ratio, rmin_min_pixels)`、
   `rmax_limit = rmax × rmax_limit_ratio`；`n_steps = 0` 时自动（步长约 2 个工作像素）
2. 每个 `rmin` 跑一次 DP，得到该 `rmin` 下的边界与 `mean_score`
3. 以第一个 `rmin` 的边界为参考，计算逐角差异的均值，再取相邻差分：

   ```
   diff[i]    = mean(|boundary_i − boundary_ref|)
   Δdiff[i]   = |diff[i] − diff[i−1]|
   ```
4. 连续 `stable_window` 个点满足 `Δdiff < stable_threshold` 记为一个稳定区
   （随包 config：`stable_window = 3`、`stable_threshold = 1 px`）
5. 稳定区内所有边界的**逐角中位数**作为该区代表边界（论文口径；
   代码里同时保留均值用于诊断）
6. 多个稳定区交给第 6、7 步筛选与仲裁

**Python 包**：`numpy`

### 第六步：显著性门限

**动机**

真实壳层外侧常有一层更暗的弥散发射，"最外层的显著梯度"未必是壳层边缘。
一致口径的 SNR 本身分不开（假边也能有 5–42σ，因为它确实是真实但弱 4–5 倍的边）；
**唯一可分离量是角度完整度 `f_sig`**：真边几乎整圈都有显著台阶，假边只有部分角度有。

**三个量**

用与边界对比度相同的平滑核传播误差（`boundary_significance.region_significance`）：

```
SE(θ)       = 局部噪声标准差（由 error_map 传播）
SE_med      = 1.253 · median(SE) / sqrt(N_eff)        N_eff = Nθ / (2√π · σ_θ)
d(θ)        = 内外条带中值差（径向台阶，条带半宽 contrast_strip_width = 4 px）
SNR_consist = median(d) / SE_med
f_sig       = frac{ |d(θ)| > k · SE(θ) }              k = significance_k_sigma = 3.0
```

注意 `stable_regions_info['boundary']` 是**绝对半径**，而 `polar_smooth` 是 ROI
（从 `rr_roi[0]` 起）。两者必须减去 `rr_roi[0]` 再对齐，否则条带错位、SNR 会变负。

**筛选规则**

```
保留 f_sig ≥ min_f_sig(0.85) 且 SNR_consist ≥ min_snr_consist(10) 的稳定区
全部不过 → 保留 SNR_consist 最高的一个（置 fallback_used）
```

`significance_gate = false` 时整步跳过，退回 v1 行为（需要 error_map 才生效）。

### 第七步：方案 D 仲裁

多个稳定区通过门限后，用四项加权打分（各项先在各候选间做 min-max 归一化）：

```
score = 0.2 · norm(mean_score)          梯度分，越大越好
      + 0.2 · norm(length)              稳定区宽度，越大越好
      + 0.2 · (1 − norm(grad_std))      梯度方向一致性，越稳越好
      + 0.4 · norm(f_sig)               角度完整度，越大越好
```

权重来自 config 的 `selection_weight_cost / _length / _std / _f_sig`
（0.2 / 0.2 / 0.2 / 0.4）。某项归一化分母为零（所有候选该值相同）时，
该项权重均摊到其余项；`f_sig` 缺失（未跑门限）时该项自动退出。

前 0.4/0.3/0.3 是原论文的三项分配，加上 `f_sig` 后重排为 0.2/0.2/0.2/0.4 ——
因为实测 `f_sig` 是唯一能把真边与"更外层的弱边"分开的量。

### 第八步：Bootstrap 众数族与不确定度

**重采样**

1. 假设测量误差服从高斯 `N(0, σ²(x, y))`
2. 生成 `N` 组噪声实现，每组叠加独立噪声后跑一次完整检测
3. 收集每次迭代的边界 `r_i(θ)`

| 场景 | clean_image | error_map | 做法 |
|------|:-----------:|:---------:|------|
| A | ✓ | ✓ | `clean_image + N(0, σ²)`，噪声不重复计入 |
| B | ✗ | ✓ | 直接在含噪图像上叠加噪声，结果乘 `1/√2` 修正 |
| C | ✗ | ✗ | 跳过，`boundary_uncertainty = None` |

场景 B 的 √2：原图本身已含噪声，再叠加一次使总方差加倍，因此 `σ = σ_bootstrap / √2`。

**为什么要聚类**

100 次迭代不是同一个答案的高斯抖动，而是**几条互不相同的候选边界**：同一圈的不同位置，
甚至内外两圈。旧做法按"行中位数"做 MAD 剔除，实测 MAD 恒为 0（半径落在整数格点），
阈值退化成"只保留行中位等于全局中位"，等于胜者全取，会误删同一族的另一半。

现在的做法（`bootstrap_boundary.cluster_boundary_modes`）：

1. 把每次迭代的边界当成一条 360 维形状向量，两两算**逐角 RMS 距离**
2. 尺度自估：`σ0 = median(每个点到第 5 近邻的距离)`
3. 以带宽 `h = σ0` 做 mean-shift，收敛到密度峰；峰附近（`0.5h` 内）的点归为一族
   （单链接层次聚类，避免收敛残差把一族拆成单点簇）
4. **取成员最多的族**（不锚定 clean 解：实测锚定在 N117 / N119 / S141 / S60 上
   族只剩 1 个成员，σ 变成 0）
5. 报告边界 = 族内逐角中位数

**两个不确定度**

```
σ_f(θ)   = std{ r_i(θ) : i 在最大族内 } · (1/√2)                        族内一致性
σ_tot(θ) = sqrt( mean{ (r_i(θ) − r_report(θ))² : i 全部有效迭代 } ) · (1/√2)   整体稳定性
```

- `boundary_uncertainty` = **σ_tot**（报告用）
- `boundary_uncertainty_mode` = **σ_f**

为什么两个都要：族小的时候 `σ_f` 会很小，但那只是"族内很一致"而不是"边界很准" ——
N113 只有 62/100 落在最大族，`σ_f = 0.05 px`，而另外 38 次离报告边界 2.45 px。
`mode_share = 族大小 / 有效迭代数` 就是给这件事的标记：`< 0.5` 说明边界不唯一，
论文/汇报必须连 share 一起给。

「有效迭代」指至少找到一条稳定边界的迭代（无稳定区的会被剔除，通常 0–2 次）；
族外成员**不剔除**，全部计入 `σ_tot`。

`bootstrap_mode_method` 可切回 `mad`（旧行为）做对照；`outlier_removal = false` 关闭筛选。

**Python 包**：`numpy`、`scipy.cluster.hierarchy`、`multiprocessing`

---

## 输出字段

| 键 | 形状 / 类型 | 含义 |
|---|---|---|
| `boundary_radii` | (360,) | 报告边界 `r(θ)`（跑过 bootstrap 时是众数族逐角中位数，否则是稳定区中位数） |
| `boundary_angles` | (360,) | 0–359° |
| `boundary_x`, `boundary_y` | (360,) | 直角坐标（`xc + r cos θ` 等） |
| `boundary_uncertainty` | (360,) 或 None | **σ_tot** |
| `boundary_uncertainty_mode` | (360,) 或 None | **σ_f** |
| `mean_uncertainty`, `max_uncertainty` | float 或 None | σ_tot 的均值 / 最大值 |
| `mean_uncertainty_mode`, `max_uncertainty_mode` | float 或 None | σ_f 的均值 / 最大值 |
| `mode_share` | float 或 None | 众数族占比（`< 0.5` = 边界不唯一） |
| `n_modes` | int 或 None | 收敛到的形状族数量 |
| `mode_scale` | float 或 None | mean-shift 的带宽 `h`（= σ0） |
| `has_stable_region`, `rmin_final`, `boundary_type`, `fallback_used` | — | 稳定区扫描结果 |
| `stable_regions_info` | list[dict] | 每个稳定区的 rmin 区间、`f_sig`、`snr_consist`、代表边界 |
| `scenario` | "A" / "B" / "C" | bootstrap 场景 |
| `n_valid_bootstrap`, `n_filtered_bootstrap` | int | 有效迭代数 / 被过滤数 |
| `boundary_confidence`, `boundary_valid` | (360,) / (360,) bool | 逐角可信度（供下游加权） |
| `_stable_result`, `_bootstrap_result`, `_resolved_params` | dict | 诊断用中间结果与最终参数 |

`save_h5_path=` 可把结果写成自描述的 HDF5（每字段带中文说明属性）；bootstrap 的
`bootstrap_boundaries`、`mode_share`、`n_modes` 以 dataset 形式保存。

---

## 椭圆先验检测

当气泡具有显著椭率时，可以用椭圆先验约束边界搜索：

```python
from boundary_detection import detect_hii_boundary_elliptical

result = detect_hii_boundary_elliptical(
    data, xc=150, yc=150, a=80, b=60, phi=np.pi/6
)
```

参数：半长轴 `a`、半短轴 `b`、位置角 `phi`（弧度）。内部把极坐标变换换成椭圆坐标，
其余环节（平滑、分数、DP、稳定区、门限、bootstrap）与圆形版本共用。

---

## 真实数据 Pipeline

针对 Spitzer GLIMPSE 8 μm 图像中 Churchwell+ (2006) 的 bubble 目录。

两种路径：

- **离线（默认，Table 6 用的就是这条）** —— `python test/run_test_plan_real.py`
  直接跑 `test/test_data/certify13/` 里十三张预清洗好的目标。
- **完整流程** —— `python test/run_test_plan_real.py --download` 走下面五步，从星表查询开始。

### 整体流程

```
[1] fetch_bubble_catalog.py    → Vizier 查询 Churchwell+ 2006 星表 → CSV
[2] download_glimpse_images.py → IRSA SIA 查询 → 下载 8 μm mosaic FITS
[3] preprocess_glimpse.py      → 亮源掩膜 + à trous 小波 inpainting → cleaned.fits, sigma.fits
[4] test_real_bubbles.py       → 边界检测 + Bootstrap → result.json, arrays.npz
[5] test_report.py             → HTML 报告
```

统一入口：`python test/run_test_plan_real.py --download`

### 预处理：点源去除

**数学原理：à trous 小波变换**

B3 spline 小波基的 à trous（带孔）算法进行 5 尺度分解：

```
I = w1 + w2 + w3 + w4 + w5 + c5

其中 w_j = c_{j-1} − c_j  (小波平面)
     c_j = c_{j-1} ∗ h_j   (卷积 B3 spline 核，核膨胀 2^j)
     c_0 = I
```

点源主要集中在 w1（最小尺度），通过迭代 inpainting 在 w1 平面上替换点源像素为周围中值。

**实现步骤**

1. **亮源掩膜**：`DAOStarFinder`（`photutils`）检测 + 峰值分档
   - peak < 1000 → 掩膜半径 5 px
   - 1000 ≤ peak < 2000 → 掩膜半径 10 px
   - peak ≥ 2000 → 掩膜半径 40 px
2. **亮源回填**：biharmonic 插值（`scipy.interpolate`）或 bg+噪声回填
3. **小波 inpainting**：`watroo.AtrousTransform`（B3spline）5 尺度分解，`inpaint_iters` 次迭代
4. **Refine**：残差图二次 `DAOStarFinder` 检测 + 精填（`n_refine_iters` 次）
5. **Sigma map**：在 w1 平面上滑动 MAD 窗口（`mad_window`），稀疏网格（`sigma_stride` 步长），
   `scipy.interpolate.griddata` 插值到全图

展源（星云结块）会被两条分支剔除：DAO 侧按剖面 `g_fwhm > 5` 且 `ee_ratio < 0.25`
把掩膜半径降为 2 px；小波侧用 DBSCAN 聚类后按 `ee_ratio < 0.276` 让整段不参与掩膜。
两条分支默认开启，可在 config 关闭回到旧行为。

**Python 包**：`watroo`（AtrousTransform/B3spline）、`photutils`（DAOStarFinder）、
`astropy.io.fits`、`scipy.ndimage`、`scipy.interpolate.griddata`、`skimage.filters`、
`skimage.morphology`

### 检测：自适应下采样

原图 1965² 直接跑 DP 太慢，先按整数因子降采样到短边约 512 px：

```
ds   = argmin_d |size // d − 512|,   d ∈ {1, 2, 4}
I_ds = gaussian_filter(I, σ = ds/2)[::ds, ::ds]
```

先高斯抗锯齿再等距采样。检测在缩略图上进行，报告的半径与不确定度按 `ds` 换算回原图像素
（同时用 `CDELT` 换算成角分/角秒）。

实测 13 个目标：9 个 `ds = 1`，N115 为 `ds = 2`，N119 / N81 / N131 为 `ds = 4`。
随包 `test_data/certify13/` 里的图**已经**是各自目标对应的 ds，`certify_13.py` 会断言
`adaptive_ds(size) == 1`，防止二次降采样。

---

## 关键参数

下表是**随包 `hii_detection_config.yaml` 的生效值**（调用点不传显式参数、也不传
`config_path` 时，`detect_hii_boundary` 会自动探测同目录下的这份 yaml）。

| 参数 | 生效值 | 说明 |
|------|------|------|
| `method` | scan | 稳定边界搜索方式：`scan`（rmin 扫描）/ `iterative`（逐步增大 rmin） |
| `smoothing_fwhm` | 2.0 px | 径向高斯平滑 FWHM，0 = 禁用 |
| `cost_map_smoothing_sigma` | 5.0 px | 角向平滑 σ（代码里除以 2.355），0 = 禁用 |
| `gradient_smoothing_sigma` | 0.0 px | Sobel 后角向平滑 σ，0 = 禁用 |
| `boundary_smoothing_sigma` | 0.0 px | 最终边界平滑 σ，0 = 禁用 |
| `rmin_start_ratio` | 0.05 | rmin 扫描起点 = `rmax × ratio` |
| `rmin_min_pixels` | 5.0 px | rmin 硬下限 |
| `rmax_limit_ratio` | 0.7 | rmin 扫描上限 = `rmax × ratio` |
| `n_steps` | 0 | rmin 采样点数（0 = 自动，步长约 2 个工作像素） |
| `stable_window` | 3 | 稳定区所需连续点数 |
| `stable_threshold` | 1 px | `Δdiff` 稳定性阈值 |
| `contrast_min` | 0.05 | 边界对比度下限（门限生效后基本不再起作用，保留向后兼容） |
| `contrast_strip_width` | 4 px | 显著性 / 对比度条带的半宽 |
| `coherence_penalty_weight` | 0.5 | 符号一致性惩罚 β，0 = 禁用 |
| `coherence_sigma` | 3.0 | 符号平滑的高斯 σ（角向） |
| `angular_snr_weighting` | false | 角向 SNR 加权 |
| `angular_snr_sigma` | 3.0 | ANSR 加权里角向平滑的高斯 σ |
| `significance_gate` | true | 显著性门限（需 error_map） |
| `min_f_sig` | 0.85 | 角度完整度下限 |
| `min_snr_consist` | 10 | 一致口径 SNR 下限 |
| `significance_k_sigma` | 3.0 | `f_sig` 的逐角阈值倍数 |
| `gradient_strip_width` | 3 px | 统计梯度方向一致性的条带半宽 |
| `selection_weight_cost` | 0.2 | 方案 D 的梯度分权重 |
| `selection_weight_length` | 0.2 | 稳定区长度权重 |
| `selection_weight_std` | 0.2 | 梯度方向一致性权重 |
| `selection_weight_f_sig` | 0.4 | 角度完整度权重 |
| `cost_normalization` | rank | score→cost：`rank`（论文口径）/ `log`（v1 口径） |
| `bootstrap_mode_method` | mode | 众数族（`mode`）/ 旧行中位 MAD（`mad`） |
| `outlier_removal` | true | 是否做迭代筛选 |
| `outlier_k` | 3.0 | MAD 的 k（`mad` 模式下生效） |
| `n_bootstrap` | 100 | Bootstrap 迭代次数，0 = 跳过 |
| `n_workers` | 10 | bootstrap 并行进程数 |
| `detect_rising_edge` | true | true = 暗→亮（rising edge） |

椭圆先验专用（`detect_hii_boundary_elliptical`）的四个键：`f_min_start_ratio` 0.05、
`f_min_min_pixels` 5.0、`f_max_limit_ratio` 0.7，语义与上表对应项相同，只是作用在椭圆坐标上。
`save_h5_path`（null）是 HDF5 输出路径。

**注意：函数内置默认值与上表不同。** `detect_hii_boundary._DEFAULTS` 里
`stable_window = 5`、`stable_threshold = 0.02`、`n_steps = 50`、
`coherence_penalty_weight = 0.0`、`contrast_min = 0.01`、`n_workers = 1`、
`cost_normalization = 'log'`。若显式传一个没写这些键的 `config_path`，
会退回这些内置值而不是上表值。

优先级：**显式传参 > `config_path` > 同目录自动探测的 yaml > `_DEFAULTS`**。

---

## 对抗噪声机制（按应用顺序）

1. `error_map` 加权 —— `1/σ²` 抑制高噪声像素
2. `angular_snr_weighting` —— 角向结构 SNR 调制梯度
3. `gradient_smoothing_sigma` —— 角向梯度平滑
4. `coherence_penalty_weight` —— 梯度符号一致性惩罚
5. `rmin_min_pixels` —— 硬下限，防止 DP 穿过噪声中心
6. `boundary_smoothing_sigma` —— 最终边界平滑
7. `contrast_min` —— 边界对比度过滤（旧口径）
8. `significance_gate` —— `f_sig` 与一致口径 SNR 过滤假稳定区
9. `bootstrap_mode_method = mode` —— 用众数族而不是"全体中位数"报告边界与误差

---

## 运行测试

所有测试命令都在克隆出来的仓库根目录执行（见上文「运行测试」）；
`python -m test…` 不能用，因为这个名称与标准库的 `test` 包冲突。

```bash
python test/run_test_plan.py                     # 7 个合成模型 × 7 个场景
python test/run_test_plan.py --model Sigmoid     # 只跑一个模型族
python test/run_test_plan.py --bootstrap-n 0     # 跳过 bootstrap（最快）
python test/run_test_plan_real.py                # 13 个目标，离线
python test/run_test_plan_real.py --download     # 星表 → 下载 → 预处理
python test/run_test_plan_real.py --only-plot    # 仅重绘已保存结果
python test/quick_test.py                        # 2 合成 + 1 真实，约 17 分钟
```

单元测试（52 项）在开发树里（`tests/`，不随发布包分发）：

```bash
python -m pytest tests/ -q
```

---

## 包结构

```
boundary_detection/                    # 核心包
├── detect_hii_boundary.py             # 入口 + 参数解析 + 双口径不确定度
├── detect_hii_boundary_elliptical.py  # 椭圆先验入口
├── find_stable_boundary.py            # 稳定边界调度（scan / iterative）
├── find_stable_boundary_by_scan.py    # rmin 扫描 + 方案 D 仲裁
├── boundary_significance.py           # 显著性门限（f_sig、一致口径 SNR）
├── extract_circle_boundary.py         # 极坐标 → 平滑 → 分数 → cost → DP
├── find_boundary_dp.py                # Viterbi DP + L-curve
├── bootstrap_boundary.py              # 重采样 + 形状众数族 + σ
├── find_global_optimal_boundary.py    # 早期全局最优实现（保留，主流程未调用）
├── hii_detection_config.yaml          # 算法参数（随包分发）
└── data/                              # 星表 CSV + 图像清单

test/                                  # 测试套件（随发布包分发）
├── test_models.py                     # 7 种合成模型生成器
├── test_generators.py                 # 径向剖面 + 二维图像生成
├── test_runner.py                     # baseline / noise / center / rmax
├── test_runner_elliptical.py          # 椭圆先验测试
├── test_analysis.py                   # 期望边界 + MRE/RMS 指标
├── test_diagnostics.py                # 诊断图（overlay / pipeline / error）
├── test_report.py                     # MD + HTML 报告
├── run_test_plan.py                   # 合成测试编排
├── run_test_plan_elliptical.py        # 椭圆测试编排
├── run_test_plan_real.py              # 真实数据：默认离线 13 目标，--download 走完整流程
├── certify_13.py                      # 13 目标证认 → Table 6 的 CSV/LaTeX
├── test_data/certify13/               # 13 张 clean 图 + 噪声图 + sources_13.json
├── preprocess_glimpse.py              # à trous 小波点源去除
├── fetch_bubble_catalog.py            # Vizier 星表查询
├── download_glimpse_images.py         # IRSA SIA 下载
├── test_real_bubbles.py               # 真实图像检测
├── quick_test.py                      # 快速流程测试
└── test_config*.yaml                  # 测试参数（seed 43、bootstrap 100）

tests/                                 # 开发树的单元测试（不随发布包分发）
docs/superpowers/specs/                # 设计文档
```
