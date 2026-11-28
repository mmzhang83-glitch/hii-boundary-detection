# boundary_detection

Automatic HII region boundary detection with bootstrap uncertainty estimation.

A full-pipeline algorithm based on **polar transform + Sobel gradient + Viterbi dynamic programming + stable boundary scanning + significance gate + bootstrap mode family**. Supports both circular and elliptical prior boundary detection, with a complete real-data pipeline (catalog query → image download → point-source removal → detection → HTML report).

The output is a per-angle boundary `r(θ)` together with two independent 1σ uncertainties: `σ_tot` (RMS deviation of all valid bootstrap iterations from the reported boundary) and `σ_f` (std within the largest shape family), the latter to be read together with `mode_share` (share of the mode family) as a flag for whether the boundary is stable under noise resampling.

---

## Installation

### Install from GitHub

```bash
# Library only: installs the boundary_detection package, no test scripts
pip install git+https://github.com/mmzhang83-glitch/hii-boundary-detection.git

# Library + bundled tests and images (required to run the paper tests)
git clone https://github.com/mmzhang83-glitch/hii-boundary-detection.git
cd hii-boundary-detection
pip install .
```

`pip install git+…` installs the library into site-packages only; the `test/`
scripts and the thirteen bundled mosaics are only present in a clone. Run the
test commands below from the cloned repository root.

#### Verify Installation

```bash
python -c "from boundary_detection import detect_hii_boundary; print('OK')"
```

#### Run Tests

Tests are plain scripts inside `test/`; run them from the cloned repository root
(the `test` package name collides with the Python standard library, so
`python -m test.…` does not work — always use the path form).

```bash
# 28 synthetic cases (Table 3/4 of the paper)
python test/run_test_plan.py

# 13 real targets, offline, from the bundled images (Table 6 of the paper)
python test/run_test_plan_real.py

# End-to-end smoke test: 2 synthetic models + 1 real target
python test/quick_test.py
python test/quick_test.py --skip-real     # synthetic only
```

`test/run_test_plan_real.py` uses the thirteen pre-downsampled Spitzer GLIMPSE
8 µm images shipped in `test/test_data/certify13/` (16 MB, cleaned image + noise
map per target), so it needs no network access and no preprocessing step. The
original download → preprocess → detect pipeline is still available:

```bash
python test/run_test_plan_real.py --download
```

Only the certified numbers of the paper (Table 6) are reproduced by the bundled
route; the full pipeline queries IRSA for the same mosaics and regenerates the
cleaned images itself.

#### Reproducing the Paper Tables

Both suites use `seed: 43` and `bootstrap_n: 100` from `test/test_config*.yaml`,
which is the configuration the paper numbers were produced with. Measured on an
Apple M4 (14 cores, 10 bootstrap workers): about 63 minutes for the synthetic
suite and 32 minutes for the real targets.

```bash
# Table 3/4 — 28 synthetic cases (4 models × 7 scenarios of the paper)
python test/run_test_plan.py --model Sigmoid --bootstrap-n 100
python test/run_test_plan.py --model Gaussian --bootstrap-n 100

# Table 6 — 13 real targets, offline (bootstrap 100 by default)
python test/run_test_plan_real.py
# or the equivalent standalone driver:
python test/certify_13.py --out certify13_out
# → certify13_out/certify_13_results.csv, certify13_out/table6_rows.tex

# Single-target spot check
python test/certify_13.py --only N3 --n-bootstrap 20 --out /tmp/quick
```

`certify_13.py` accepts `--sources`, `--data-dir`, `--config`, `--out`,
`--n-bootstrap`, `--rmax-scale`, `--only` and `--no-plots`. For every target it
writes `<out>/<T>/<T>_result.h5`, an overlay PNG, a pipeline PNG and
`summary.json`; at the end it writes the Table 6 CSV and a ready-to-paste LaTeX
row per target.

Dependencies: `numpy>=1.24,<2` `scipy` `matplotlib` `astropy` `pyyaml`
`scikit-image` `astroquery` `watroo`, Python ≥ 3.10

---

## Quick Start

```python
from boundary_detection import detect_hii_boundary

result = detect_hii_boundary(data, xc=150, yc=150, rmax=80)

result["boundary_radii"]             # (360,) per-angle boundary radius
result["boundary_uncertainty"]       # (360,) σ_tot
result["boundary_uncertainty_mode"]  # (360,) σ_f (read together with mode_share)
result["mode_share"]                 # mode-family share; < 0.5 means the boundary is not unique
result["boundary_x"], result["boundary_y"]
```

With an error map (mandatory for real data, otherwise the significance gate
cannot be enabled):

```python
result = detect_hii_boundary(data, xc=xc, yc=yc, rmax=rmax, error_map=sigma_map)
```

---

## Algorithm

### Overview

The code is an eight-stage pipeline; each section below corresponds to one stage
(the implementing module is given in parentheses).

```
input: data + (xc, yc) + rmax
  │
  ▼
[1] polar transform ───── manual_polar_transform            (extract_circle_boundary.py)
  │                       cartesian → (r, θ) grid, ROI r ∈ [rmin, rmax]
  ▼
[2] smoothing ─────────── gaussian_filter1d (radial: mirror, angular: wrap)
  ▼
[3] score and cost map ── Sobel(axis=0) → error weighting → angular SNR / gradient smoothing
  │                       → score = dv² / Δr → normalise to u → cost = 1 − u
  │                       → sign-coherence penalty β·(1 − coherence)
  ▼
[4] DP optimal path ───── Viterbi + closure padding         (find_boundary_dp.py)
  │                       smoothness weight α from an L-curve
  ▼
[5] stable-region scan ── sweep rmin, find intervals with an unchanged boundary
  │                                                          (find_stable_boundary_by_scan.py)
  ▼
[6] significance gate ─── f_sig ≥ 0.85 and SNR_consist ≥ 10 (boundary_significance.py)
  ▼
[7] plan-D arbitration ── four-term weighting 0.2/0.2/0.2/0.4
  ▼
[8] bootstrap families ── mean-shift in shape space            (bootstrap_boundary.py)
  │                       → r(θ), family share, σ_tot / σ_f
  ▼
output: boundary_radii, boundary_x/y, boundary_uncertainty (σ_tot),
        boundary_uncertainty_mode (σ_f), mode_share, n_modes, rmin_final, ...
```

### Step 1: Polar Transform

**Mathematics**

With `(xc, yc)` as the origin, the ROI is mapped onto an `(r, θ)` grid:

```
x = xc + r·cos θ
y = yc + r·sin θ        r ∈ [rmin, rmax], θ sampled at 360 angles
```

**Implementation**

`manual_polar_transform()` maps with trigonometric functions and samples with
`scipy.ndimage.map_coordinates` (bilinear), with `Nr = ceil(rmax) + 1` radial
samples and `Nθ = 360` angles, producing an `(Nr, 360)` array.

The inner search radius `rmin` is not fixed: the outer scan supplies `rmin_scale`
and the code uses `rmin = rmax / rmin_scale`, starting the ROI at row
`r_min_idx = floor(rmin)`. In elliptical mode the ratio is mapped to elliptical
coordinates through `f_min = 1/rmin_scale`.

If the caller passes a precomputed polar image (cache), the number of rows is
validated against `rmax`; a mismatch raises instead of silently misaligning.

**Python packages**: `scipy.ndimage.map_coordinates`

### Step 2: Smoothing

**Mathematics**

Two one-dimensional Gaussian passes, each along one axis:

```
I_r(r, θ) = G_σr * I(r, θ)        along r (axis=0), σ_r = smoothing_fwhm / 2.355
I_s(r, θ) = G_σθ * I_r(r, θ)      along θ (axis=1), σ_θ = cost_map_smoothing_sigma / 2.355
```

**Implementation**

`scipy.ndimage.gaussian_filter1d`: radially with `mode='mirror'` (avoids edge
artefacts at rmin/rmax) and angularly with `mode='wrap'` (360° periodicity).
A parameter of 0 skips the corresponding pass.

Effective values in the bundled config: `smoothing_fwhm = 2.0 px`,
`cost_map_smoothing_sigma = 5.0 px`.

**Python packages**: `scipy.ndimage.gaussian_filter1d`

### Step 3: Gradient Score and Cost Map

#### 3a. Radial Sobel

**Mathematics**

The radial Sobel kernel (normalised by `1/8`) is a difference over two pixels:

```
[-1, 0, 1]
[-2, 0, 2] · 1/8
[-1, 0, 1]
```

**Implementation**

```python
dv_raw = scipy.ndimage.sobel(polar_smooth, axis=0, mode='mirror')
```

`mode='mirror'` pads both radial ends by reflection. Because the difference spans
2 px, `pixel_dr = 2.0` is used later to convert the gradient to a per-pixel
distance.

**Python packages**: `scipy.ndimage.sobel`

#### 3b. Error Weighting

With an `error_map`, the map is first transformed to polar coordinates by the same
`manual_polar_transform`, then the gradient is weighted:

```
w(r, θ)  = 1 / (σ²(r, θ) + 1e-8)
dv(r, θ) = dv_raw(r, θ) · w(r, θ)
```

Gradients in noisy pixels are suppressed. Without an `error_map` the step is
skipped (`w = 1`).

#### 3c. Gradient Angular Smoothing (optional)

When `gradient_smoothing_sigma > 0`, an extra Gaussian pass runs along the angular
axis after Sobel (`mode='wrap'`, σ = parameter / 2.355) to reduce gradient jumps
between neighbouring angles. The bundled config sets `0.0` (off).

#### 3d. Angular SNR Weighting (optional)

With `angular_snr_weighting = true`, the gradient is modulated by the ratio of
signal to high-frequency residual:

```
I_mean(θ) = I_s smoothed along θ
noise(θ)  = |I_s − I_mean| smoothed along θ
SNR(θ)    = |dv| / (noise + 1e-10)
w         = SNR² / (1 + SNR²)
dv        = dv · w
```

`w` approaches 1 on strong structure and 0 in pure noise. Off by default in the
bundled config.

**Python packages**: `scipy.ndimage.gaussian_filter1d`

#### 3e. Gradient Sign-Coherence Penalty

**Mathematics**

On a real shell rim the radial gradient keeps the same sign across neighbouring
angles, whereas in noise it flips randomly:

```
s(θ)      = sign(dv)                 flipped when detect_rising_edge = false
coherence = |gaussian_filter1d(s, σ = coherence_sigma, axis=1, mode='wrap')|
penalty   = β · (1 − coherence)
cost     += penalty
```

`β = coherence_penalty_weight` (0.5 in the bundled config, 0.0 as the function
default), `coherence_sigma = 3.0`. The implementation smooths the sign map
angularly instead of using a sliding window, which is naturally periodic over 360°
and cheaper.

#### 3f. Score and Cost

**Mathematics**

```
pixel_dr = 2.0
score(r, θ) = dv(r, θ)² / pixel_dr        only where dv matches detect_rising_edge
score(r, θ) = 0                           elsewhere (not normalised)

u(r, θ) = (log score − min log score) / (max log score − min log score)   # cost_normalization = log
u(r, θ) = rank(score) / (N_v − 1)                                          # cost_normalization = rank (default)

cost(r, θ) = (1 − u(r, θ)) + 1e-6         dv matches the rising edge
cost(r, θ) = 1.1                          dv does not
```

`N_v` is the number of pixels that satisfy the rising-edge condition.

- `score ∝ dv²` emphasises strong gradients and suppresses weak ones; dividing by
  `pixel_dr` converts it to a per-pixel distance.
- Pixels that do not satisfy `detect_rising_edge` are excluded from the ranking
  and receive the fixed penalty `1.1` — larger than the upper bound of the data
  term (`1 + 1e-6`), so the path does not cross them.
- **`rank` (default, the paper formulation)**: `u` is the rank percentile of the
  score among valid pixels, with the highest score at `u = 1` and the lowest at
  `u = 0`. A few very bright pixels therefore cannot saturate the scale and weak
  edges are not squashed into one bin.
- **`log` (v1 formulation, kept only to reproduce older results)**: a min-max
  normalisation of `log score`, compressing the dynamic range.
- The default is written in the bundled config (`rank`); the signature default of
  `detect_hii_boundary` is `log`, and an explicit argument takes precedence.

**Python packages**: `numpy`

### Step 4: DP Optimal Path

**Mathematics**

On the cost map `C(r, θ)` of shape `Nr × 360`, find a closed path `p(θ)`:

```
minimize  Σ_θ C(p(θ), θ) + α · Σ_θ (p(θ) − p(θ−1))²
```

The first term is the data term (summed cost along the path), the second the
smoothness term (squared radius jumps between neighbouring angles).

**Viterbi recursion**

Each angle is a stage and each candidate radius a state, with transition cost
`α·(i−k)²`:

```
dp[θ][i] = C(i, θ) + min_k { dp[θ−1][k] + α·(i−k)² }
```

`Nr² · Nθ` transitions give the global optimum, and backtracking recovers the path.

**Closure**: the cost map is padded by half a period on both angular sides
(`pad = Nθ // 2`), so `p(359)` can join `p(0)` smoothly; the padding is trimmed
afterwards and the middle `Nθ` columns are kept.

**Python packages**: `numpy`

#### 4a. L-curve Penalty Selection

The smoothness weight α cannot be fixed a priori, so it is chosen with an L-curve:

1. run the DP for `α ∈ np.logspace(-6, 2, 30)`, recording
   - fidelity = mean cost along the path
   - roughness = sum of squared radius differences
2. truncate both ends: drop the flat tail where the relative change of roughness
   is below 1%, and the leading segment that changes too fast
3. normalise `(log fidelity, log roughness)` each to [0, 1] and take the point
   **farthest from the chord joining the two end points** (the geometric knee, not
   the maximum-curvature point)
4. rerun the DP with that α to obtain the final boundary

With fewer than 3 valid points the median of `logspace` is used. If all roughness
values are zero (perfectly flat boundaries) the smallest α is taken.

**Python packages**: `numpy`

### Step 5: Stable Boundary Scan

**Motivation**

The DP needs `rmin` (an inner masking radius). Too small and central noise
interferes; too large and the true boundary is masked out. There is, however, an
interval `[rmin_start, rmax_limit]` in which changing `rmin` barely moves the
detected boundary — that interval is the "stable region".

**Implementation**

1. sampling range: `rmin_start = max(rmax × rmin_start_ratio, rmin_min_pixels)`,
   `rmax_limit = rmax × rmax_limit_ratio`; `n_steps = 0` means automatic
   (about 2 working pixels per step)
2. run one DP per `rmin`, keeping the boundary and `mean_score`
3. take the first `rmin` boundary as reference and compute, per point, the mean
   difference and its successive difference:

   ```
   diff[i]  = mean(|boundary_i − boundary_ref|)
   Δdiff[i] = |diff[i] − diff[i−1]|
   ```
4. `stable_window` consecutive settings with `Δdiff < stable_threshold` form one
   stable region (bundled config: `stable_window = 3`, `stable_threshold = 1 px`)
5. the **per-angle median** of all boundaries inside the region is its representative
   boundary (the paper formulation; the mean is kept for diagnostics)
6. several regions are passed on to stages 6 and 7

**Python packages**: `numpy`

### Step 6: Significance Gate

**Motivation**

A real shell is often surrounded by fainter diffuse emission, so "the outermost
significant gradient" is not necessarily the shell rim. A consistent-definition
SNR alone cannot separate the two (the false edge also reaches 5–42σ, because it
is a real but 4–5× weaker edge); **the only separable quantity is the angular
completeness `f_sig`** — a true edge shows a significant step around nearly the
whole circle, a false one only over part of it.

**Three quantities**

Errors are propagated with the same smoothing kernel used for the boundary
contrast (`boundary_significance.region_significance`):

```
SE(θ)       = local noise standard deviation (propagated from error_map)
SE_med      = 1.253 · median(SE) / sqrt(N_eff)      N_eff = Nθ / (2√π · σ_θ)
d(θ)        = difference of the inner/outer strip medians (radial step,
              strip half-width contrast_strip_width = 4 px)
SNR_consist = median(d) / SE_med
f_sig       = frac{ |d(θ)| > k · SE(θ) }            k = significance_k_sigma = 3.0
```

Note that `stable_regions_info['boundary']` holds **absolute radii** while
`polar_smooth` is an ROI starting at `rr_roi[0]`. The offset must be subtracted
before aligning the strips, otherwise the strips are misplaced and the SNR turns
negative.

**Filtering rule**

```
keep regions with f_sig ≥ min_f_sig (0.85) and SNR_consist ≥ min_snr_consist (10)
if none passes → keep the one with the highest SNR_consist (sets fallback_used)
```

With `significance_gate = false` the whole stage is skipped and the v1 behaviour
returns (the gate requires an `error_map`).

### Step 7: Plan-D Arbitration

When several regions pass the gate, they are ranked by a four-term weighted score
(each term min-max normalised across the candidates):

```
score = 0.2 · norm(mean_score)          gradient score, higher is better
      + 0.2 · norm(length)              region width, higher is better
      + 0.2 · (1 − norm(grad_std))      gradient-direction consistency, steadier is better
      + 0.4 · norm(f_sig)               angular completeness, higher is better
```

The weights come from `selection_weight_cost / _length / _std / _f_sig` in the
config (0.2 / 0.2 / 0.2 / 0.4). If a normalisation denominator is zero (all
candidates share that value) the weight is redistributed over the remaining terms;
an absent `f_sig` (gate not run) drops that term.

The first three terms were 0.4/0.3/0.3 in the original paper; adding `f_sig`
rebalances them to 0.2/0.2/0.2/0.4, because `f_sig` is empirically the only
quantity that separates the true rim from a fainter, more extended edge.

### Step 8: Bootstrap Mode Family and Uncertainties

**Resampling**

1. assume measurement errors follow `N(0, σ²(x, y))`
2. draw `N` noise realisations, add each to the image and run a full detection
3. collect the per-iteration boundaries `r_i(θ)`

| scenario | clean_image | error_map | procedure |
|------|:-----------:|:---------:|------|
| A | ✓ | ✓ | `clean_image + N(0, σ²)`, noise is not counted twice |
| B | ✗ | ✓ | noise added on top of an already noisy image, results scaled by `1/√2` |
| C | ✗ | ✗ | skipped, `boundary_uncertainty = None` |

The √2 in scenario B: the image already carries noise, and adding another
realisation doubles the variance, hence `σ = σ_bootstrap / √2`.

**Why clustering**

The 100 iterations are not Gaussian jitter around one answer but **several
distinct candidate boundaries**: different positions of the same ring, or even an
inner and an outer ring. The previous approach removed outliers with a MAD
computed on per-iteration median radii; in practice the MAD is exactly 0 (the
medians sit on integer grid points), so the threshold degenerates to "keep only the
iterations whose median equals the global median" — a winner-takes-all rule that
discards half of the very family it should keep.

The current approach (`bootstrap_boundary.cluster_boundary_modes`):

1. treat each iteration's boundary as a 360-dimensional shape vector and compute
   pairwise **per-angle RMS distances**
2. estimate the scale from the data: `σ0 = median(distance to the 5th neighbour)`
3. run mean-shift with bandwidth `h = σ0` to the density peaks; points within
   `0.5h` of a peak form one family (single-linkage hierarchical clustering, so
   convergence residuals cannot split one family into single-point clusters)
4. **take the largest family** (no anchoring to the clean solution: anchoring was
   measured to leave a single-member family on N117 / N119 / S141 / S60, making
   σ collapse to 0)
5. the reported boundary is the per-angle median inside that family

**Two uncertainties**

```
σ_f(θ)   = std{ r_i(θ) : i in the largest family } · (1/√2)                within-family consistency
σ_tot(θ) = sqrt( mean{ (r_i(θ) − r_report(θ))² : i in all valid runs } ) · (1/√2)   overall stability
```

- `boundary_uncertainty` = **σ_tot** (the reported value)
- `boundary_uncertainty_mode` = **σ_f**

Both are needed because a small family yields a small `σ_f`, which reflects
"consistent within the family" rather than "accurate": on N113 only 62 of 100
iterations fall in the largest family with `σ_f = 0.05 px`, while the other 38 sit
2.45 px away from the reported boundary. `mode_share = family size / valid
iterations` is exactly that flag: `< 0.5` means the boundary is not unique, and any
paper or report has to quote the share together with the median.

"Valid iteration" means an iteration that found at least one stable region
(iterations without one are dropped, usually 0–2); members outside the largest
family are **not** dropped and all enter `σ_tot`.

`bootstrap_mode_method` can switch back to `mad` (the old behaviour) for
comparison; `outlier_removal = false` disables filtering.

**Python packages**: `numpy`, `scipy.cluster.hierarchy`, `multiprocessing`

---

## Output Fields

| key | shape / type | meaning |
|---|---|---|
| `boundary_radii` | (360,) | reported boundary `r(θ)` (per-angle median of the mode family after bootstrap, otherwise of the stable region) |
| `boundary_angles` | (360,) | 0–359° |
| `boundary_x`, `boundary_y` | (360,) | cartesian coordinates (`xc + r cos θ`, …) |
| `boundary_uncertainty` | (360,) or None | **σ_tot** |
| `boundary_uncertainty_mode` | (360,) or None | **σ_f** |
| `mean_uncertainty`, `max_uncertainty` | float or None | mean / max of σ_tot |
| `mean_uncertainty_mode`, `max_uncertainty_mode` | float or None | mean / max of σ_f |
| `mode_share` | float or None | mode-family share (`< 0.5` = boundary not unique) |
| `n_modes` | int or None | number of shape families found |
| `mode_scale` | float or None | mean-shift bandwidth `h` (= σ0) |
| `has_stable_region`, `rmin_final`, `boundary_type`, `fallback_used` | — | stable-region scan results |
| `stable_regions_info` | list[dict] | per-region rmin interval, `f_sig`, `snr_consist`, representative boundary |
| `scenario` | "A" / "B" / "C" | bootstrap scenario |
| `n_valid_bootstrap`, `n_filtered_bootstrap` | int | valid iterations / filtered ones |
| `boundary_confidence`, `boundary_valid` | (360,) / (360,) bool | per-angle reliability (for downstream weighting) |
| `_stable_result`, `_bootstrap_result`, `_resolved_params` | dict | intermediate results and resolved parameters for diagnostics |

Passing `save_h5_path=` writes a self-describing HDF5 file (each field carries a
Chinese description attribute); `bootstrap_boundaries`, `mode_share` and `n_modes`
are stored as datasets.

---

## Elliptical Prior Detection

When a bubble is markedly elliptical, constrain the search with an elliptical prior:

```python
from boundary_detection import detect_hii_boundary_elliptical

result = detect_hii_boundary_elliptical(
    data, xc=150, yc=150, a=80, b=60, phi=np.pi/6
)
```

Parameters: semi-major axis `a`, semi-minor axis `b`, position angle `phi` in
radians. The polar transform is replaced by elliptical coordinates; every other
stage (smoothing, score, DP, stable regions, gate, bootstrap) is shared with the
circular version.

---

## Real-Data Pipeline

Targets are the bubbles of the Churchwell+ (2006) catalogue observed by Spitzer
GLIMPSE at 8 μm.

Two routes:

- **Offline (default, the one used for Table 6)** — `python test/run_test_plan_real.py`
  runs the thirteen pre-cleaned targets shipped in `test/test_data/certify13/`.
- **Full pipeline** — `python test/run_test_plan_real.py --download` runs the five
  steps below, starting from the catalogue query.

### Overview

```
[1] fetch_bubble_catalog.py    → Vizier query of Churchwell+ 2006 → CSV
[2] download_glimpse_images.py → IRSA SIA query → download 8 μm mosaic FITS
[3] preprocess_glimpse.py      → bright-source mask + à trous inpainting → cleaned.fits, sigma.fits
[4] test_real_bubbles.py       → detection + bootstrap → result.json, arrays.npz
[5] test_report.py             → HTML report
```

Single entry point: `python test/run_test_plan_real.py --download`

### Preprocessing: Point-Source Removal

**Mathematics: à trous wavelet transform**

A B3-spline à trous (with-holes) decomposition over 5 scales:

```
I = w1 + w2 + w3 + w4 + w5 + c5

where w_j = c_{j-1} − c_j  (wavelet planes)
      c_j = c_{j-1} ∗ h_j   (B3 spline kernel, dilated by 2^j)
      c_0 = I
```

Point sources live mostly in the smallest scale `w1`; iterative inpainting replaces
those pixels with the local median there.

**Implementation steps**

1. **bright-source mask**: `DAOStarFinder` (`photutils`) plus peak binning
   - peak < 1000 → mask radius 5 px
   - 1000 ≤ peak < 2000 → mask radius 10 px
   - peak ≥ 2000 → mask radius 40 px
2. **fill**: biharmonic interpolation (`scipy.interpolate`) or background + noise
3. **wavelet inpainting**: `watroo.AtrousTransform` (B3spline), 5 scales,
   `inpaint_iters` iterations
4. **refine**: second `DAOStarFinder` pass on the residual image
   (`n_refine_iters` iterations)
5. **sigma map**: sliding MAD window (`mad_window`) on `w1` over a sparse grid
   (`sigma_stride`), interpolated with `scipy.interpolate.griddata`

Extended structures (nebulous knots) are rejected by two branches: on the DAO side
a profile with `g_fwhm > 5` and `ee_ratio < 0.25` reduces the mask radius to 2 px;
on the wavelet side a DBSCAN segment with `ee_ratio < 0.276` is excluded entirely.
Both branches are on by default and can be switched off in the config.

**Python packages**: `watroo` (AtrousTransform/B3spline), `photutils`
(DAOStarFinder), `astropy.io.fits`, `scipy.ndimage`,
`scipy.interpolate.griddata`, `skimage.filters`, `skimage.morphology`

### Detection: Adaptive Downsampling

A 1965² image is too slow for a direct DP, so it is first downsampled to about
512 px on the short side with an integer factor:

```
ds   = argmin_d |size // d − 512|,   d ∈ {1, 2, 4}
I_ds = gaussian_filter(I, σ = ds/2)[::ds, ::ds]
```

Anti-aliasing comes first, then equidistant sampling. The detection runs on the
thumbnail and the radii and uncertainties are converted back to native pixels
(with `CDELT` also used for arcmin/arcsec units).

Of the thirteen targets, nine have `ds = 1`, N115 has `ds = 2`, and N119 / N81 /
N131 have `ds = 4`. The images shipped in `test_data/certify13/` are **already**
at their target's `ds`, and `certify_13.py` asserts `adaptive_ds(size) == 1` to
prevent a second downsampling.

---

## Key Parameters

The table lists the **effective values of the bundled
`hii_detection_config.yaml`** (used when the caller passes neither an explicit
argument nor a `config_path`, so `detect_hii_boundary` auto-detects the YAML next
to the package).

| parameter | effective value | description |
|------|------|------|
| `method` | scan | stable-boundary search: `scan` (rmin sweep) / `iterative` (grow rmin step by step) |
| `smoothing_fwhm` | 2.0 px | radial Gaussian FWHM, 0 = off |
| `cost_map_smoothing_sigma` | 5.0 px | angular smoothing σ (divided by 2.355 in code), 0 = off |
| `gradient_smoothing_sigma` | 0.0 px | angular smoothing after Sobel, 0 = off |
| `boundary_smoothing_sigma` | 0.0 px | final boundary smoothing, 0 = off |
| `rmin_start_ratio` | 0.05 | rmin scan start = `rmax × ratio` |
| `rmin_min_pixels` | 5.0 px | hard lower bound on rmin |
| `rmax_limit_ratio` | 0.7 | rmin scan end = `rmax × ratio` |
| `n_steps` | 0 | number of rmin samples (0 = automatic, about 2 working pixels per step) |
| `stable_window` | 3 | consecutive points required for a stable region |
| `stable_threshold` | 1 px | `Δdiff` stability threshold |
| `contrast_min` | 0.05 | boundary-contrast lower bound (largely superseded by the gate, kept for compatibility) |
| `contrast_strip_width` | 4 px | half-width of the significance / contrast strip |
| `coherence_penalty_weight` | 0.5 | sign-coherence penalty β, 0 = off |
| `coherence_sigma` | 3.0 | Gaussian σ of the sign smoothing (angular) |
| `angular_snr_weighting` | false | angular SNR weighting |
| `angular_snr_sigma` | 3.0 | Gaussian σ of the angular smoothing inside the SNR weighting |
| `significance_gate` | true | significance gate (requires error_map) |
| `min_f_sig` | 0.85 | angular-completeness lower bound |
| `min_snr_consist` | 10 | consistent-definition SNR lower bound |
| `significance_k_sigma` | 3.0 | per-angle threshold factor of `f_sig` |
| `gradient_strip_width` | 3 px | half-width of the strip used for the gradient-direction consistency |
| `selection_weight_cost` | 0.2 | plan-D weight of the gradient score |
| `selection_weight_length` | 0.2 | weight of the region length |
| `selection_weight_std` | 0.2 | weight of the gradient-direction consistency |
| `selection_weight_f_sig` | 0.4 | weight of the angular completeness |
| `cost_normalization` | rank | score→cost: `rank` (paper) / `log` (v1) |
| `bootstrap_mode_method` | mode | mode family (`mode`) / legacy per-iteration median MAD (`mad`) |
| `outlier_removal` | true | whether to filter iterations |
| `outlier_k` | 3.0 | MAD factor (effective in `mad` mode) |
| `n_bootstrap` | 100 | number of bootstrap iterations, 0 = skip |
| `n_workers` | 10 | bootstrap worker processes |
| `detect_rising_edge` | true | true = dark→bright (rising edge) |

Four keys are specific to the elliptical prior (`detect_hii_boundary_elliptical`):
`f_min_start_ratio` 0.05, `f_min_min_pixels` 5.0 and `f_max_limit_ratio` 0.7 have the
same meaning as the corresponding rows above, applied to elliptical coordinates;
`save_h5_path` (null) is the HDF5 output path.

**Note that the built-in function defaults differ from the table.**
`detect_hii_boundary._DEFAULTS` uses `stable_window = 5`, `stable_threshold = 0.02`,
`n_steps = 50`, `coherence_penalty_weight = 0.0`, `contrast_min = 0.01`,
`n_workers = 1` and `cost_normalization = 'log'`. Passing an explicit
`config_path` that omits these keys falls back to those defaults rather than to the
table above.

Priority: **explicit argument > `config_path` > auto-detected YAML > `_DEFAULTS`**.

---

## Noise-Robustness Mechanisms (in application order)

1. `error_map` weighting — `1/σ²` suppresses noisy pixels
2. `angular_snr_weighting` — angular structure SNR modulates the gradient
3. `gradient_smoothing_sigma` — angular gradient smoothing
4. `coherence_penalty_weight` — gradient sign-coherence penalty
5. `rmin_min_pixels` — hard lower bound, keeps the DP out of the noisy centre
6. `boundary_smoothing_sigma` — final boundary smoothing
7. `contrast_min` — boundary-contrast filter (legacy definition)
8. `significance_gate` — `f_sig` and consistent-definition SNR reject false regions
9. `bootstrap_mode_method = mode` — report the mode family instead of an all-iteration median

---

## Running the Tests

All test commands run from the cloned repository root (see "Run Tests" above);
`python -m test…` does not work because the name collides with the standard
library `test` package.

```bash
python test/run_test_plan.py                     # 7 synthetic models × 7 scenarios
python test/run_test_plan.py --model Sigmoid     # one model family only
python test/run_test_plan.py --bootstrap-n 0     # skip bootstrap (fastest)
python test/run_test_plan_real.py                # 13 targets, offline
python test/run_test_plan_real.py --download     # catalog → download → preprocess
python test/run_test_plan_real.py --only-plot    # redraw saved results only
python test/quick_test.py                        # 2 synthetic + 1 real, ~17 minutes
```

The 52 unit tests live in the development tree (`tests/`, not shipped in the
release package):

```bash
python -m pytest tests/ -q
```

---

## Package Layout

```
boundary_detection/                    # core package
├── detect_hii_boundary.py             # entry point, parameter resolution, dual uncertainties
├── detect_hii_boundary_elliptical.py  # elliptical-prior entry point
├── find_stable_boundary.py            # stable-boundary dispatch (scan / iterative)
├── find_stable_boundary_by_scan.py    # rmin scan + plan-D arbitration
├── boundary_significance.py           # significance gate (f_sig, consistent SNR)
├── extract_circle_boundary.py         # polar → smoothing → score → cost → DP
├── find_boundary_dp.py                # Viterbi DP + L-curve
├── bootstrap_boundary.py              # resampling + shape mode family + σ
├── find_global_optimal_boundary.py    # early global-optimum implementation (kept, unused by the main path)
├── hii_detection_config.yaml          # algorithm parameters (shipped)
└── data/                              # catalogue CSV + image manifest

test/                                  # test suite (shipped in the release package)
├── test_models.py                     # 7 synthetic model generators
├── test_generators.py                 # radial profiles + 2D image generation
├── test_runner.py                     # baseline / noise / center / rmax
├── test_runner_elliptical.py          # elliptical-prior tests
├── test_analysis.py                   # expected boundary + MRE/RMS metrics
├── test_diagnostics.py                # diagnostic figures (overlay / pipeline / error)
├── test_report.py                     # MD + HTML reports
├── run_test_plan.py                   # synthetic test driver
├── run_test_plan_elliptical.py        # elliptical test driver
├── run_test_plan_real.py              # real data: offline 13 targets by default, --download for the full pipeline
├── certify_13.py                      # 13-target certification → Table 6 CSV/LaTeX
├── test_data/certify13/               # 13 cleaned images + noise maps + sources_13.json
├── preprocess_glimpse.py              # à trous point-source removal
├── fetch_bubble_catalog.py            # Vizier catalogue query
├── download_glimpse_images.py         # IRSA SIA download
├── test_real_bubbles.py               # real-image detection
├── quick_test.py                      # fast end-to-end check
└── test_config*.yaml                  # test parameters (seed 43, bootstrap 100)

tests/                                 # unit tests of the development tree (not shipped)
docs/superpowers/specs/                # design documents
```
