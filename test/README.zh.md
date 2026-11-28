# 测试套件说明

## 测试内容

### 合成模型测试（run_test_plan.py）

对 7 种合成 HII 区模型执行 7 类场景（baseline、noise 10 %/30 %、center offset 10/30/50 %、rmax=150）；论文用的是其中四个（Sigmoid k=1/k=5、Gaussian Ring σ=5/σ=10）。

| 模型 | 径向轮廓 | 可调参数 |
|------|----------|----------|
| Sharp Step | 阶跃函数：A (r≤R₀)，B (r>R₀) | `crater_r0`, `crater_a`, `crater_b` |
| Linear Ramp | 线性过渡区 | `ramp_half_widths`: [5, 10] |
| Sigmoid | 平滑 S 形过渡 | `sigmoid_ks`: [1, 5] |
| Gaussian Ring | 高斯峰在 R₀ 处 | `ring_sigmas`: [5, 10] |

| 测试类型 | 目的 | Bootstrap | 通过标准 |
|----------|------|:---------:|----------|
| baseline | 干净图像，无噪声 | 禁用 | MRE < 2.0 px |
| noise | 加性高斯噪声，信号幅值的 10 % 与 30 % | N 次 | MRE < 5.0 px |
| center | 中心偏移敏感度（10–50%） | N 次 | 仅报告 |
| rmax | 搜索半径敏感度（150 px） | N 次 | 仅报告 |

### 真实数据测试（run_test_plan_real.py）

默认对 `test_data/certify13/` 里自带的 13 个斯皮策 GLIMPSE 8 µm 目标做离线证认，
复现论文 Table 6。原来的联网流程（catalog → download → preprocess → detect → report）
用 `--download` 保留。

### 随包证认数据（`test_data/certify13/`）

| 文件 | 内容 |
|---|---|
| `<T>_cleaned_ds{ds}.fits` | 去过点源的 8 µm mosaic（float32，保留 WCS） |
| `<T>_sigma_ds{ds}.fits` | 同一数组的逐像素 1σ 噪声图 |
| `sources_13.json` | glon/glat、星表半长轴、搜索半径，以及当年用的降采样因子 |

Churchwell+ (2006) 的 13 个目标，合计 16 MB。`ds` 是论文那轮实际用的因子
（9 个为 1、N115 为 2、N119/N81/N131 为 4）；数组已是降采样后的结果，喂回管线会判为
`ds = 1`，不会再降一次——`certify_13.py` 里有断言。

`certify_13.py` 复现论文 Table 6（平均半径、σ_f、σ_tot、σ_tot/r̄、mode share），
同时输出 CSV 与可直接粘贴的 LaTeX 行。

## 代码结构

```
├── run_test_plan.py              # 合成模型测试编排
├── run_test_plan_elliptical.py   # 椭圆先验测试编排
├── run_test_plan_real.py         # 真实数据：默认离线 13 目标，--download 走旧流程
├── certify_13.py                 # 13 目标证认 → Table 6 的 CSV/LaTeX
├── test_data/certify13/          # 13 张 clean 图 + 噪声图 + sources_13.json
├── quick_test.py                 # 快速验证（Sigmoid + Gaussian + Real）
├── test_models.py                # 合成模型定义
├── test_generators.py            # 径向轮廓 + 2D 图像生成
├── test_runner.py                # baseline/noise/center/rmax 测试
├── test_runner_elliptical.py     # 椭圆测试
├── test_real_bubbles.py          # 真实图像边界检测
├── test_analysis.py              # 期望边界 + MRE/RMS 指标
├── test_diagnostics.py           # 诊断图（overlay/pipeline/error）
├── test_report.py                # MD + HTML 报告
├── fetch_bubble_catalog.py       # Vizier 星表查询
├── download_glimpse_images.py    # IRSA SIA 下载
├── preprocess_glimpse.py         # à trous 小波点源去除
├── test_config.yaml              # 合成测试参数
├── test_config_elliptical.yaml   # 椭圆测试参数
├── test_config_real.yaml         # 真实数据 pipeline 参数
└── logging_setup.py              # 日志配置
```

## 使用方法

```bash
# 所有命令都在仓库根目录执行（见顶层 README）
python test/run_test_plan.py                     # 7 模型 × 7 场景
python test/run_test_plan.py --model Sigmoid     # 只跑一个模型族
python test/run_test_plan.py --bootstrap-n 0     # 跳过 Bootstrap（最快）

# 真实数据
python test/run_test_plan_real.py                # 离线 13 目标
python test/run_test_plan_real.py --download     # 星表 → 下载 → 预处理
python test/run_test_plan_real.py --only-plot    # 仅重绘已保存结果

# 快速验证
python test/quick_test.py                        # 2 合成 + 1 真实
python test/quick_test.py --skip-real            # 跳过真实数据
```

### CLI 参数（run_test_plan.py）

| 参数 | 说明 |
|------|------|
| `--model MODEL` | 仅运行匹配此子串的模型 |
| `--bootstrap-n N` | Bootstrap 迭代次数 |
| `--n-workers N` | 并行进程数 |
| `--skip-noise` | 跳过噪声扫描 |
| `--no-sensitivity` | 跳过中心偏移 + rmax 测试 |
| `--seed N` | 随机种子 |
| `--config PATH` | 配置文件路径 |

### 诊断图

| 图 | 内容 |
|----|------|
| overlay.png | 全图 + 缩放 + 误差带 + 极坐标 uncertainty 面板 |
| pipeline.png | 6-panel：极坐标 → 平滑 → 梯度 → score → cost → 截面 |
| error.png | 检测 − 期望 vs 角度 |
| algo_diag.png | rmin 扫描 Δdiff 曲线 + 候选边界 |
