# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

天文 HII 区（电离氢区）边界自动检测与不确定性估计。
Core pipeline: polar transform → Sobel gradient → score/cost map → DP (Viterbi) → stable boundary scan → bootstrap uncertainty.

算法原理和参数详见 `README.zh.md` / `README.en.md`，这里只记录 Claude 操作需要的工作流信息。

## MCP Tools: code-review-graph

**ALWAYS use code-review-graph MCP tools before Grep/Glob/Read** to explore code. The graph is faster and gives structural context (callers, dependents, test coverage).

| Tool | Use |
|------|-----|
| `semantic_search_nodes` / `query_graph` | Find functions/classes by name or callers/callees |
| `get_impact_radius` | Understand blast radius of changes |
| `detect_changes` + `get_review_context` | Code review |
| `refactor_tool(mode="dead_code")` | Find unreferenced functions |

Fall back to Grep/Glob only when the graph doesn't cover what you need.

## Entry points

```python
from boundary_detection import detect_hii_boundary, detect_hii_boundary_elliptical

result = detect_hii_boundary(data, xc=150, yc=150, rmax=80, error_map=error_map)
# Returns: boundary_radii, boundary_x/y, boundary_uncertainty, scenario, rmin_final, ...
```

`detect_hii_boundary` resolves params by priority: **explicit arg > config file > `hii_detection_config.yaml` auto-detect > built-in defaults**

When bootstrap runs, `result["boundary_radii"]` is the **per-angle median across bootstrap iterations**, not the original scan's boundary (kept in `_stable_result`).

## Source code structure（三副本体系）

| 层级 | 路径 | Import 方式 | 编辑后生效 |
|------|------|------------|-----------|
| **① 开发源** | 根目录 `.py` 文件 | 根级绝对导入（`from xxx import`） | 直接生效 |
| **② pip 安装副本** | `boundary_detection/` + `test/` | 相对导入（`from .xxx import`） | `pip install -e .` |
| **③ 分发包副本** | `package/boundary_detection/` + `package/test/` | 包绝对导入（`from boundary_detection.xxx import`） | `python build_package.py` |

**总是编辑 ①（根目录源文件）**，然后同步到 ②③。

## Editable install

```bash
pip install -e .                                 # 安装 boundary_detection/ + test/
```

开发时直接在根目录 `.py` 文件上编辑。`pip install -e .` 只需首次或 import 结构变化时运行。

## Run tests

```bash
python run_test_plan.py                          # all models × 4 test types
python run_test_plan.py --model "Sharp Step"     # substring filter
python run_test_plan.py --bootstrap-n 0          # disable bootstrap (fastest)
python run_test_plan.py --n-workers 4            # parallel bootstrap

# Elliptical
python run_test_plan_elliptical.py --model "Elliptical" --bootstrap-n 10

# Smoketest
python quick_test.py                 # Sigmoid + Gaussian Ring + Real Pipeline
python quick_test.py --skip-real     # skip real pipeline (fast)

# Pytest unit tests
python -m pytest tests/ -v          # run all unit tests
python -m pytest tests/test_bootstrap_parallel.py -v  # single test file
```

Output: `test_plots/test_plan_result_<suffix>.html` + `.md`.

### Test validation framework

- `test_analysis.py` — `compute_expected_boundary()` simulates the 1D processing chain (polar → smooth → Sobel → score → argmax) to compute analytically expected radii; `compare_boundaries()` computes MRE/RMS/max_error/angular_std metrics
- `test_models.py` — `ModelImage` dataclass with `.clean_image`, `.radial_func`, `.expected_radius`; constructors: `make_sharp_step`, `make_sigmoid`, `make_gaussian_ring`, `make_linear_ramp`, `make_sigmoid_elliptical`
- `test_generators.py` — Low-level radial profile functions: `crater_sharp`, `crater_sigmoid`, `gaussian_ring`, `make_radial_image`, `make_elliptical_image`
- `test_argmax_baseline.py` — Argmax boundary (no DP) for comparison baseline

## Dependencies

Python ≥ 3.10, key packages: `numpy>=1.24,<2`, `scipy` (smoothing, sobel, interpolation), `matplotlib`, `astropy` (FITS, WCS, visualization), `scikit-image` (polar transform), `pyyaml`, `watroo` (à trous wavelet), `photutils` (star finding), `astroquery` (Vizier/IRSA queries).

## Known gotcha: low bootstrap + small noise

When `noise_sigma` is small (e.g., 5% of signal) and `n_bootstrap` is low (e.g., 5), all iterations may return identical boundaries → `boundary_uncertainty = all zeros`. Increase `n_bootstrap` (50–100).

## Logging

Logger hierarchy (auto-configured at import):

```
hii_boundary                     ← detect_hii_boundary
├── .extract                     ← extract_circle_boundary
│   ├── .polar                   ← manual_polar_transform
│   └── .dp                      ← L-curve + Viterbi DP
├── .scan                        ← rmin scan
├── .bootstrap                   ← resampling
└── .test                        ← test runner
```

**Standalone mode**: console INFO only (stderr, compact).
**Test mode** (`run_test_plan.py`): console INFO + `test_plan.log` (DEBUG, timestamped) + `test_plan.jsonl` (INFO, structured).

## Configuration

Config files in 3 paths (根目录 + `boundary_detection/` + `package/boundary_detection/`):

| File | Role |
|------|------|
| `hii_detection_config.yaml` | 算法参数：平滑、rmin、coherence、bootstrap |
| `test_config.yaml` | 测试参数：模型、噪声、偏移、seed |
| `test_config_elliptical.yaml` | 椭圆测试参数 |
| `test_config_real.yaml` | 真实数据参数（bubbles、bootstrap_n） |

Priority: **explicit arg > --config file > hii_detection_config.yaml auto-detect > built-in defaults**

## Result dictionary structure

`detect_hii_boundary()` returns a dict with these key groups:

| Group | Keys | Source |
|-------|------|--------|
| **Boundary (polar)** | `boundary_radii`, `boundary_angles` (both 360,) | bootstrap median (if ran) else stable scan |
| **Boundary (cartesian)** | `boundary_x`, `boundary_y` (360,) | computed from polar + center |
| **Uncertainty** | `boundary_uncertainty` (360,) or None; `mean_uncertainty`, `max_uncertainty` | bootstrap std |
| **Center** | `xc`, `yc`, `rmax` | input parameters |
| **Stable region** | `rmin_final`, `boundary_type`, `has_stable_region`, `fallback_used`, `stable_regions_info` | find_stable_boundary |
| **Bootstrap metadata** | `scenario` (A/B/C), `correction_applied`, `n_valid_bootstrap`, `n_filtered_bootstrap` | bootstrap_boundary |
| **Reliability** | `boundary_confidence` (360,), `boundary_valid` (bool 360,), `confidence_threshold` | extract_circle_boundary |
| **Internal** | `_stable_result`, `_bootstrap_result`, `_resolved_params` | full sub-results for diagnostics |

Intermediate sub-result dicts (`_stable_result`, `_extract_result`) contain polar images, cost maps, score maps, DV maps, etc. for diagnostic plotting. See `test_diagnostics.py` for how these are consumed.

## HDF5 save

Pass `save_h5_path=Path("result.h5")` to `detect_hii_boundary()` to save the result as a self-describing HDF5 file with per-field Chinese descriptions in attributes.

## Bundled data

Pre-packaged with the pip-installable package:

| Path | Contents |
|------|----------|
| `boundary_detection/data/catalog/bubble_catalog.csv` | Churchwell+2006 bubble catalog (fetched from Vizier by `fetch_bubble_catalog.py`) |
| `boundary_detection/data/images/*_8um_science.fits` | Sample GLIMPSE 8µm images (N131, N18, N59, S13, S167) |

## Utility scripts (not part of core pipeline)

| Script | Purpose |
|--------|---------|
| `astro_morphology.py` | Fractal dimension, longest axis, morphological metrics from detected boundaries |
| `plot_morphology_stats.py` | Boundary morphology statistics plotting |
| `plot_morphology_vs_rgal.py` | Morphology vs galactic radius |
| `plot_reff_c_relation.py` | Effective radius vs confinement factor |
| `plot_extinction_morph_analysis.py` | Extinction-morphology correlation analysis |
| `diagnose_bootstrap_stable_regions.py` | Per-bootstrap-iteration stable region diagnosis (debug tool) |
| `debug_polar_transform.py` | Polar transform debugging |
| `test_contrast_deep_diagnostic.py` | Contrast depth analysis |
| `test_contrast_gradient_diagnostic.py` | Contrast vs gradient analysis |
| `test_bg_alignment.py` | Background alignment tests |
| `test_build_epsf.py` | PSF construction tests |
| `test_psf_subtraction.py` | PSF subtraction tests |
| `test_argmax_baseline.py` | Argmax baseline vs DP comparison |
| `auto_adjust_log_ticks.py` | Matplotlib log-tick helper for diagnostic plots |
| `backup_from_server.py` / `backup_to_server.py` | Server backup utilities |

## Morphology analysis

After detection, `calculate_astro_morphology()` in `astro_morphology.py` computes:
- Longest axis (degree), fractal dimension, asymmetry
- Used by `plot_morphology_stats.py` and `plot_morphology_vs_rgal.py` for scientific analysis

## Key algorithm parameters quick reference

> **下表列的是 `hii_detection_config.yaml` 的生效值**（即实际跑测试时用的值，because 调用点不传显式参数、也不传 `config_path`，所以自动探测到 `boundary_detection/hii_detection_config.yaml`）。
> **注意**：`detect_hii_boundary._DEFAULTS` / `find_stable_boundary*.py` 的**函数内置默认值与下表不同**：
> `stable_window` 5→**3**、`stable_threshold` 0.02→**1**、`contrast_min` 0.01→**0.05**、`n_steps` 50→**0**、`coherence_penalty_weight` 0.0→**0.5**。
> 若显式传 `config_path=` 指向一个未设这些键的配置文件，会退回**内置默认值**而非下表值。

| Parameter | Default | Effect | Tuning direction |
|-----------|---------|--------|-----------------|
| `smoothing_fwhm` | 2.0 px | Radial smoothing before Sobel | ↑ for noisy images |
| `cost_map_smoothing_sigma` | 5.0 px | Angular smoothing of cost map | ↑ for jagged boundaries |
| `coherence_penalty_weight` | 0.5 | Gradient sign consistency penalty | ↑ for noisy/lossy data |
| `stable_window` | **3** | Consecutive stable rmin points | ↑ for broader stability criteria |
| `stable_threshold` | **1** (px) | Max diff change for stability | ↑ to find wider stable regions |
| `contrast_min` | **0.05** | Minimum boundary contrast | ↑ to filter noise paths |
| `angular_snr_weighting` | false | Per-angle SNR modulation | Enable for spatially-varying noise |
| `boundary_smoothing_sigma` | 0.0 px | Post-DP boundary smoothing | ↑ for smoother boundaries |
| `rmin_min_pixels` | 5.0 | Minimum inner radius (native px; ÷d after downsampling) | ↑ to avoid noisy center |
| `n_steps` | 0 (auto) | Rmin scan resolution (自动 = 每 2 working px 一个点) | ↓ for faster, ↑ for finer |

## Real data test pipeline

```bash
python run_test_plan_real.py                                 # 全流程
python run_test_plan_real.py --config test_config_real.yaml  # 显式指定配置
python run_test_plan_real.py --only-plot                     # 仅重画图
```

Standalone steps:
```bash
python fetch_bubble_catalog.py 5                   # Vizier 查询
python download_glimpse_images.py bubble_catalog.csv  # 下载图像
python preprocess_glimpse.py --name N131            # 点源去除
python test_real_bubbles.py 10 --rmax-scale 1.2    # 边界检测
```

### 预处理口径（`preprocess_glimpse.py`，2026-10-13 起）

亮源掩膜半径的**分档量**有四种口径，优先级 **photocal > flux > sigma > 绝对**（后者为向后兼容的旧行为）：

| 口径 | 关键参数 | 分档量 |
|---|---|---|
| **photocal** | `photocal=True`；`mag_low=4.75`、`mag_high=5.80` | `m_true = −2.5·log₁₀(flux) + ZP`（ZP 由 **VizieR II/293** 星表逐图定标） |
| sigma | `peak_sigma_low/high`（现 150 / 1315） | `peak / bg_rms` |
| flux | `flux_low` / `flux_high` | DAOStarFinder 的 `flux` 列 |
| 绝对（旧） | `peak_threshold_low/high`（1000 / 2000） | `peak`（MJy/sr） |

半径固定 `peak_radius_low/mid/high = 5 / 10 / 45`，再 clip 到 `[2, 50]`；refine 阶段固定 10 px。
**默认全部未启用 ⇒ 旧绝对口径（逐像素向后兼容）**。

`photocal` 的实现要点（Step 3b，位于亮源检测与回填之间）：
- 需要 `header`（WCS）与 `output_dir`；星表缓存 `<output_dir>/catalogs/{name}_II293.ecsv`，定标图 `{name}_photocal.png`（左 `m_cal` vs 星表、右残差）；
- 匹配 <2 px、同一星表源取 `flux` 最大者；`ZP = median(m_cat − m_DAO)`（3σ-clip）；
- 回退：匹配数 < `catalog_min_matches`(5) → 解析零点 `ZP₀ − 2.5·log₁₀(bg_rms)`（`ZP₀=10.589`）；星表不可用 → 回退绝对判据。
- 实测：`m_cat = a·m_DAO + b`，**a = 0.98–1.06**、RMS 0.06–0.14 mag；N131 完整 bootstrap 回归无显著变化。

## README 同步策略

**README 的权威来源是根目录**（`README.zh.md` + `README.en.md`）。`build_package.py` 的 `_ensure_doc_files()` 会自动从根目录复制到 `package/`。

如需修改 README，**编辑根目录版本**，然后重新打包即可。

## GitHub 安装测试

`package-github/` 目录用于克隆并测试 GitHub 远程仓库的安装和运行：

```bash
git clone https://github.com/mmzhang83-glitch/hii-boundary-detection.git
cd hii-boundary-detection
pip install -e .
python test/run_test_plan.py --model "Sharp Step" --bootstrap-n 0
```

该目录在 `.gitignore` 中（如果不在则添加 `package-github/`），不会被本地 git 跟踪。

## 打包流程

**触发词："打包"** — 自动执行：

1. **语法检查** — `python -c "compile(open('xxx.py').read(), 'xxx.py', 'exec')"`
2. **清理重建** — `python package/build_package.py --clean`
3. **验证导入** — `python -c "from boundary_detection import detect_hii_boundary; print('OK')"`
4. **报告结果** — 版本号、模块列表、安装状态

`build_package.py` 从根目录复制文件到 `package/`，改写 import 路径（`from xxx` → `from .xxx` 或 `from boundary_detection.xxx`），并自动复制 README 和数据文件。

## 推送 github

**触发词："推送github"**

### 核心原则

- **本地提交**：`git add -A` 跟踪源码/文档/内置数据，用于本地备份（`test_plots*/` 测试产物与 `coadd.weight.fits`、`Gum31_*.fits` 等原始数据已由 `.gitignore` 排除，避免仓库膨胀）
- **远程推送**：仅 `package/` 子目录 → GitHub，根目录开发文件不推送

### 步骤

```bash
# 1. 暂存所有变更（本地备份）
git add -A
git commit -m "feat: ..."

# 2. 仅推送 package/ 到 GitHub
git -c http.proxy=http://127.0.0.1:7890 \
    -c https.proxy=http://127.0.0.1:7890 \
    subtree push --prefix=package origin main
```

### 注意事项

- `git subtree push` 自动提取 `package/` 路径的历史并重写，不包含根目录其他文件
- 首次推送后远程只有 `package/` 内容
- 需配置 Git 凭证 + FlClash 代理（`127.0.0.1:7890`）
- Commit message 前缀：`feat:` / `fix:` / `docs:` / `test:`
- **历史重写后**（2026-07-05 瘦身，`.git` 3.6G→96M）：`origin/main` 与新历史无共同祖先，`git subtree push` 会被拒绝，需 force。手动拆分后强推：
  ```bash
  git subtree split --prefix=package -b pkg-tmp
  git -c http.proxy=http://127.0.0.1:7890 -c https.proxy=http://127.0.0.1:7890 \
      push -f origin pkg-tmp:main
  git branch -D pkg-tmp
  ```
- 旧历史完整备份：`/Users/miaomiao/Science/data/pillars/py_git_backup_20260705.bundle`

## 负 MRE（内向偏移）排查结论

**现象**：合成模型测试中 Gaussian Ring 和 Sigmoid k=5 的噪声/偏移测试显示系统性负 MRE（检测边界偏内）。

**结论：DP 算法本身不产生内向偏移。** 两个独立成因：

1. **Gaussian Ring gradient score 天然不对称** — Gauss 梯度峰值在 `r=R0-σ`，外侧快速趋零、内侧缓慢衰减 → Cost map 外侧墙陡内侧墙缓 → 噪声扰动下 argmin 更易偏内。DP 将偏移从 -3.5px 压缩到 -0.5px。
2. **ROI 搜索域不对称**（Sigmoid 高噪声场景）— `rmin=5, rmax=95, R0=60`，内侧 55px 缓冲 vs 外侧 35px。噪声淹没信号时 argmin 均匀采样偏内。DP 将 100 个独立种子的平均 MRE 从 -5.11px 纠正到 **-0.03px（t=-0.26，不显著）**。

**实际影响**：偏移 < 2px，远小于 PASS 阈值（5px），对天文数据应用可忽略。

## 接续开发

> 接续开发或新会话处理本项目时，**先 read `PROGRESS.md`**（当前状态摘要 + 最近进展，倒序）再动手。

- `CLAUDE.md`（本文件）= 项目稳态信息，自动加载，≤ 5KB 目标；不写开发流水。
- `PROGRESS.md` = 开发动态日志（倒序）；会话结束 / 里程碑必须追加；只读摘要 + 最近 3–10 条即可，需要更早背景再 grep 或回读。
- 单点设计细节见 `docs/superpowers/plans/` 与 `docs/superpowers/specs/`；`PROGRESS.md` 超过 ~50KB 时把旧段剪入 `docs/history/`。
