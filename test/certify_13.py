#!/usr/bin/env python3
"""Reproduce the 13-target boundary certification (paper Table 6).

This script is the packaged, self-contained version of the certification driver
used for the paper.  It ships with thirteen pre-downsampled Spitzer GLIMPSE 8 µm
images (cleaned image + per-pixel sigma map) and the source list, so it runs
offline and needs no preprocessing:

    python test/certify_13.py                 # all 13 targets, 100 bootstraps
    python test/certify_13.py --only N3,N131  # a subset
    python test/certify_13.py --n-bootstrap 20 --only N3 --out /tmp/quick

Outputs, per target plus a summary table:

    <out>/<T>/<T>_result.h5, <T>_overlay.png, <T>_pipeline.png, summary.json
    <out>/certify_13_results.csv     # Table 6 numbers (CSV)
    <out>/table6_rows.tex            # same rows, ready to paste into LaTeX

Note: the module name ``test`` collides with the Python standard library, so the
test modules are plain scripts with absolute sibling imports; always run them by
path (``python test/certify_13.py``), never with ``python -m test.…``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from astropy.io import fits  # noqa: E402

try:  # sibling test modules: run by path, never as ``python -m test.…``
    from test_real_bubbles import test_single_bubble, overlay_polar_roi
    from test_diagnostics import plot_boundary_overlay
except ModuleNotFoundError:  # invoked from the repository root instead of test/
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_real_bubbles import test_single_bubble, overlay_polar_roi
    from test_diagnostics import plot_boundary_overlay

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "test_data" / "certify13"
DEFAULT_SOURCES = DATA_DIR / "sources_13.json"
DEFAULT_CONFIG = HERE / "test_config_real.yaml"

# catalog semimajor axis <R> in arcmin, for the Table 6 reference column
CATALOG_R_ARCMIN = {
    "N113": 0.57, "N115": 3.17, "N117": 1.66, "N119": 4.56, "N3": 0.85,
    "N81": 8.95, "S109": 1.52, "S115": 0.94, "S12": 0.79, "S141": 1.46,
    "S159": 0.40, "S60": 1.09, "N131": 6.55,
}

ORDER = ["N113", "N115", "N117", "N119", "N3", "N81", "S109",
         "S115", "S12", "S141", "S159", "S60", "N131"]


def adaptive_ds(size: int, target: int = 512) -> int:
    """Downsampling factor the pipeline would choose for an image of this size.

    The shipped images are already downsampled (mixed factors 1/2/4).  Feeding
    them back returns 1, which is what we assert when running.
    """
    if size < target:
        return 1
    return sorted((abs(size // d - target), d) for d in (1, 2, 4))[0][1]


def pixel_scale_arcmin(header) -> float:
    """Arcmin per pixel from a (already downsampled) FITS header."""
    for key in ("CDELT1", "CD1_1"):
        if key in header:
            return abs(float(header[key])) * 60.0
    raise KeyError("header has neither CDELT1 nor CD1_1")


def certify_one(name, meta, data_dir, out_root, config, n_bootstrap,
                rmax_scale, make_plots=True):
    """Run one target and return its summary dict."""
    ds_src = int(meta.get("ds", 1))
    cleaned_p = data_dir / f"{name}_cleaned_ds{ds_src}.fits"
    sigma_p = data_dir / f"{name}_sigma_ds{ds_src}.fits"
    for p in (cleaned_p, sigma_p):
        if not p.exists():
            raise FileNotFoundError(p)

    with fits.open(cleaned_p) as hdul:
        cleaned = hdul[0].data.astype(float)
        header = hdul[0].header
    size = int(cleaned.shape[0])
    ds_applied = adaptive_ds(size)
    if ds_applied != 1:  # pragma: no cover - guards against double downsampling
        raise RuntimeError(f"{name}: image {size}px would be downsampled again "
                           f"(ds={ds_applied}); ship the certified arrays as-is")

    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in config.items()}
    cfg.setdefault("detection", {}).pop("cleanmap_downsamp_scale", None)

    r_base = float(meta.get("Rout_arcmin") or CATALOG_R_ARCMIN.get(name, 1.0))
    t0 = time.time()
    print(f"[{name}] {size}x{size} px (ds={ds_src}), n_bootstrap={n_bootstrap} …",
          flush=True)
    result = test_single_bubble(
        name=name,
        glon=float(meta["glon"]),
        glat=float(meta["glat"]),
        Rout_arcmin=r_base,
        fits_cleaned=cleaned_p,
        fits_sigma=sigma_p,
        config=cfg,
        output_dir=out_dir,
        rmax_scale=rmax_scale,
        n_bootstrap=n_bootstrap,
        showfile=out_dir / f"{name}_algo_diag.png",
    )
    res = result.result or {}

    if make_plots:
        try:
            from test_diagnostics import plot_polar_pipeline
            extr = (res.get("_stable_result") or {}).get("_extract_result") or {}
            if "polar_roi" in extr:
                plot_polar_pipeline(
                    extr["polar_roi"], extr["polar_smooth"], extr["score_map"],
                    extr["dv_map"], extr["cost_map"], extr["cost_map_radii"],
                    np.asarray(extr.get("boundary_radii",
                                        res.get("boundary_radii"))),
                    np.asarray(extr.get("boundary_angles", np.arange(360))),
                    np.asarray(extr["rr_roi"]),
                    save_path=out_dir / f"{name}_pipeline.png",
                    title=name,
                )
            radii = np.asarray(res.get("boundary_radii"), dtype=float)
            unc = res.get("boundary_uncertainty")
            xc = float(res.get("xc", size / 2))
            yc = float(res.get("yc", size / 2))
            rmax_px = float(res.get("rmax", size / 2))
            polar, rr, _lo, _hi = overlay_polar_roi(
                cleaned, xc, yc, radii, np.asarray(unc) if unc is not None else None,
                rmin_final=res.get("rmin_final"), rmax_pixel=rmax_px)
            ms, nm = res.get("mode_share"), res.get("n_modes")
            tail = f"  ·  mode_share={ms:.2f} ({nm} modes)" if ms is not None else ""
            plot_boundary_overlay(
                image=cleaned, xc=xc, yc=yc,
                r_detected=radii,
                angles=np.linspace(0, 2 * np.pi, len(radii)),
                r_expected=float(np.mean(radii)),
                save_path=out_dir / f"{name}_overlay.png",
                title=f"{name} — Detected Boundary ±1σ{tail}",
                boundary_uncertainty=np.asarray(unc) if unc is not None else None,
                show_expected=False,
                polar_image=polar, polar_rr=rr,
            )
        except Exception as exc:  # plots are convenience, never fatal
            print(f"[{name}] diagnostic plots failed: {exc}", flush=True)

    scale_arcmin = pixel_scale_arcmin(header)
    r_px = res.get("boundary_radii")
    s_tot = res.get("boundary_uncertainty")
    s_f = res.get("boundary_uncertainty_mode")
    summary = {
        "name": name,
        "ds_from_sources": ds_src,
        "ds_applied": ds_applied,
        "size_px": size,
        "rmax_base_arcmin": r_base,
        "mean_radius_px": round(float(np.nanmean(r_px)), 4) if r_px is not None else None,
        "mean_uncertainty_px": round(float(np.nanmean(s_tot)), 4) if s_tot is not None else None,
        "mean_uncertainty_mode_px": round(float(np.nanmean(s_f)), 4) if s_f is not None else None,
        "scenario": res.get("scenario"),
        "n_valid_bootstrap": res.get("n_valid_bootstrap"),
        "mode_share": round(float(res["mode_share"]), 2) if res.get("mode_share") is not None else None,
        "n_modes": res.get("n_modes"),
        "success": bool(result.success),
        "elapsed_s": round(time.time() - t0, 1),
    }
    # derived, in the paper's units
    if summary["mean_radius_px"] is not None:
        r_arcmin = summary["mean_radius_px"] * scale_arcmin
        summary["mean_radius_arcmin"] = round(r_arcmin, 3)
        if summary["mean_uncertainty_px"] is not None:
            st = summary["mean_uncertainty_px"] * scale_arcmin * 60.0
            summary["sigma_tot_arcsec"] = round(st, 2)
            summary["sigma_tot_over_r_pct"] = round(100.0 * st / (r_arcmin * 60.0), 1)
        if summary["mean_uncertainty_mode_px"] is not None:
            summary["sigma_f_arcsec"] = round(
                summary["mean_uncertainty_mode_px"] * scale_arcmin * 60.0, 2)
    summary["pixel_scale_arcmin"] = round(scale_arcmin, 5)
    summary["catalog_R_arcmin"] = CATALOG_R_ARCMIN.get(name)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[{name}] done in {summary['elapsed_s']}s  "
          f"r={summary.get('mean_radius_arcmin')}'  "
          f"sigma_f={summary.get('sigma_f_arcsec')}\"  "
          f"sigma_tot={summary.get('sigma_tot_arcsec')}\"  "
          f"share={summary['mode_share']}", flush=True)
    return summary


def write_tables(rows, out_root):
    """Write the Table 6 numbers as CSV and as paste-ready LaTeX rows."""
    rows = [r for r in rows if r.get("success")]
    rows.sort(key=lambda r: ORDER.index(r["name"]) if r["name"] in ORDER else 99)

    csv_p = out_root / "certify_13_results.csv"
    header = ("target,catalog_R_arcmin,mean_radius_arcmin,sigma_f_arcsec,"
              "sigma_tot_arcsec,sigma_tot_over_r_pct,mode_share,ds,pixel_scale_arcmin")
    lines = [header]
    for r in rows:
        lines.append(",".join(str(x) for x in (
            r["name"], r.get("catalog_R_arcmin"), r.get("mean_radius_arcmin"),
            r.get("sigma_f_arcsec"), r.get("sigma_tot_arcsec"),
            r.get("sigma_tot_over_r_pct"), r["mode_share"],
            r["ds_from_sources"], r["pixel_scale_arcmin"])))
    csv_p.write_text("\n".join(lines) + "\n")

    tex_p = out_root / "table6_rows.tex"
    tex = []
    for r in rows:
        tex.append(
            f"{r['name']:5s} & {r.get('catalog_R_arcmin', 0):.2f} & "
            f"{r.get('mean_radius_arcmin', 0):.2f} & "
            f"{r.get('sigma_f_arcsec', 0):.2f} & "
            f"{r.get('sigma_tot_arcsec', 0):.2f} & "
            f"{r.get('sigma_tot_over_r_pct', 0):.1f} & "
            f"{r['mode_share']:.2f} \\\\")
    tex_p.write_text("\n".join(tex) + "\n")
    return csv_p, tex_p


def main() -> int:
    p = argparse.ArgumentParser(
        description="13-target boundary certification (paper Table 6)")
    p.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out", type=Path, default=Path("certify13_out"))
    p.add_argument("--n-bootstrap", type=int, default=100)
    p.add_argument("--rmax-scale", type=float, default=1.2)
    p.add_argument("--only", type=str, default=None,
                   help="comma-separated subset, e.g. N3,N131")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    import yaml
    config = yaml.safe_load(open(args.config))
    sources = json.loads(Path(args.sources).read_text())
    targets = sources.get("targets", sources)

    if args.only:
        want = [x.strip() for x in args.only.split(",") if x.strip()]
        missing = [w for w in want if w not in targets]
        if missing:
            print(f"[error] unknown target(s): {', '.join(missing)}\n"
                  f"  available: {', '.join(sorted(targets))}", flush=True)
            return 2
        targets = {k: targets[k] for k in want}

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, meta in targets.items():
        rows.append(certify_one(
            name, meta, Path(args.data_dir), args.out, config,
            args.n_bootstrap, args.rmax_scale, make_plots=not args.no_plots))

    # merge with any earlier per-target summaries in this output dir
    table = {}
    for sp in sorted(Path(args.out).glob("*/summary.json")):
        row = json.loads(sp.read_text())
        table[row["name"]] = row
    for r in rows:
        table[r["name"]] = r
    csv_p, tex_p = write_tables(list(table.values()), Path(args.out))

    failed = [r["name"] for r in rows if not r.get("success")]
    print(f"\n=== {len(rows)} target(s) this run, {len(table)} in table ===")
    print(f"CSV : {csv_p}\nTeX : {tex_p}")
    if failed:
        print(f"[error] failed: {', '.join(failed)}", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
