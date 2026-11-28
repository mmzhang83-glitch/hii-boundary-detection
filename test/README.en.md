# Test Suite Documentation

## Test Contents

### Synthetic Model Tests (run_test_plan.py)

Runs 7 scenario types (baseline, noise 10 %/30 %, centre offset 10/30/50 %, rmax=150) on 7 synthetic HII region models; the paper uses the four in bold.

| Model | Radial Profile | Tunable Parameters |
|-------|---------------|-------------------|
| Sharp Step | Step function: A (r≤R₀), B (r>R₀) | `crater_r0`, `crater_a`, `crater_b` |
| Linear Ramp | Linear transition | `ramp_half_widths`: [5, 10] |
| Sigmoid | Smooth S-curve transition | `sigmoid_ks`: [1, 5] |
| Gaussian Ring | Gaussian peak at R₀ | `ring_sigmas`: [5, 10] |

| Test Type | Purpose | Bootstrap | Pass Criteria |
|-----------|---------|:---------:|---------------|
| baseline | Clean image, no noise | disabled | MRE < 2.0 px |
| noise | Additive Gaussian noise, 10 % and 30 % of the signal amplitude | N iterations | MRE < 5.0 px |
| center | Center offset sensitivity (10–50%) | N iterations | report only |
| rmax | Search radius sensitivity (150 px) | N iterations | report only |

### Real Data Tests (run_test_plan_real.py)

By default this runs the offline 13-target certification on the Spitzer GLIMPSE
8 µm images bundled in `test_data/certify13/` (see below) and reproduces the
paper's Table 6. The original network pipeline — catalog → download →
preprocess → detect → report — is still available with `--download`.

### Bundled certify data (`test_data/certify13/`)

| File | Content |
|---|---|
| `<T>_cleaned_ds{ds}.fits` | point-source-cleaned 8 µm mosaic (float32, WCS preserved) |
| `<T>_sigma_ds{ds}.fits` | per-pixel 1σ noise map for the same array |
| `sources_13.json` | glon/glat, catalog semimajor axis, search radius, and the downsample factor used |

Thirteen targets from Churchwell+ (2006), 16 MB in total. `ds` is the factor
applied when the paper's run was made (9 targets at 1, N115 at 2, N119/N81/N131
at 4); the arrays are shipped already downsampled, so feeding them back into the
pipeline yields `ds = 1` and no further resampling. `certify_13.py` asserts this.

`certify_13.py` reproduces the paper's Table 6 (mean radius, σ_f, σ_tot,
σ_tot/r̄, mode share) and writes both a CSV and paste-ready LaTeX rows.

## Code Structure

```
├── run_test_plan.py              # Synthetic model test orchestrator
├── run_test_plan_elliptical.py   # Elliptical prior test orchestrator
├── run_test_plan_real.py         # Real data: offline 13 targets, or --download
├── certify_13.py                 # 13-target certification → Table 6 CSV/LaTeX
├── test_data/certify13/          # 13 cleaned images + noise maps + sources_13.json
├── quick_test.py                 # Quick smoke test (Sigmoid + Gaussian + Real)
├── test_models.py                # Synthetic model definitions
├── test_generators.py            # Radial profiles + 2D image generation
├── test_runner.py                # baseline/noise/center/rmax tests
├── test_runner_elliptical.py     # Elliptical tests
├── test_real_bubbles.py          # Real image boundary detection
├── test_analysis.py              # Expected boundary + MRE/RMS metrics
├── test_diagnostics.py           # Diagnostic plots (overlay/pipeline/error)
├── test_report.py                # MD + HTML report generator
├── fetch_bubble_catalog.py       # Vizier catalog query
├── download_glimpse_images.py    # IRSA SIA download
├── preprocess_glimpse.py         # à trous wavelet point source removal
├── test_config.yaml              # Synthetic test parameters
├── test_config_elliptical.yaml   # Elliptical test parameters
├── test_config_real.yaml         # Real data pipeline parameters
└── logging_setup.py              # Logging configuration
```

## Usage

```bash
# All commands are run from the repository root (see the top-level README)
python test/run_test_plan.py                     # 7 models × 7 scenarios
python test/run_test_plan.py --model Sigmoid     # one model family
python test/run_test_plan.py --bootstrap-n 0     # skip bootstrap (fastest)

# Real data
python test/run_test_plan_real.py                # offline 13 targets
python test/run_test_plan_real.py --download     # catalog → download → preprocess
python test/run_test_plan_real.py --only-plot    # re-plot saved results

# Quick verification
python test/quick_test.py                        # 2 synthetic + 1 real
python test/quick_test.py --skip-real            # skip real data
```

### CLI Parameters (run_test_plan.py)

| Parameter | Description |
|-----------|-------------|
| `--model MODEL` | Run only models matching this substring |
| `--bootstrap-n N` | Bootstrap iterations |
| `--n-workers N` | Parallel processes |
| `--skip-noise` | Skip noise sweep |
| `--no-sensitivity` | Skip center offset + rmax tests |
| `--seed N` | Random seed |
| `--config PATH` | Path to config file |

### Diagnostic Plots

| Plot | Content |
|------|---------|
| overlay.png | Full image + zoom + error band + polar uncertainty panel |
| pipeline.png | 6-panel: polar → smoothed → gradient → score → cost → cross-section |
| error.png | Detected − expected vs angle |
| algo_diag.png | rmin scan Δdiff curve + candidate boundaries |
