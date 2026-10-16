"""逐源形态测量（基于 ``photutils.profiles``），用于区分点源与展源。

设计/用途见 ``work_spitzer/runs/2026-10-14-n131-morphology/README.md``。

核心思路：`CurveOfGrowth` 给出累积孔径流量曲线 → 环绕能量分数（EE）与
含 50%/90% 通量的半径；`RadialProfile` 给出径向面亮度曲线的**高斯拟合 FWHM**。
这三类量都是**绝对尺度**指标，点源由 PSF 定死、展源显著偏大，
因此可直接与「典型 PSF」比较，不依赖阈值先验。

与 `preprocess_glimpse._aperture_photometry` 的区别：
前者只给「一个固定孔径的总流量」，本模块给**随半径变化**的形态信息。

用法::

    from source_morphology import measure_source_morphology
    tbl = measure_source_morphology(work_data, np.column_stack([x, y]), table=stars)
    tbl.write("morphology.csv", overwrite=True)
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ---- 默认口径 ----------------------------------------------------------------
DEFAULT_RADII = np.arange(1.0, 21.0, 1.0)   # 曲线半径网格（像素），1–20 px
EE_RADII = (2.0, 3.0, 5.0, 8.0, 12.0, 20.0)  # 取 EE 分数的半径
EE_FRACS = (0.5, 0.9)                       # 求半径用的 EE 分数
# 本底环：默认放在曲线范围**之外**（避免把要被测量的「展源尾巴」自己扣掉）
BG_ANNULUS_PAD = (1.0, 6.0)


def _sigma_clip_median(values, sigma=3.0, maxiters=5):
    from astropy.stats import sigma_clip
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    clipped = sigma_clip(v, sigma=sigma, maxiters=maxiters, masked=True)
    good = np.asarray(v)[~clipped.mask]
    return float(np.median(good)) if good.size else float(np.median(v))


def measure_source_morphology(
    data: np.ndarray,
    positions,
    *,
    radii=DEFAULT_RADII,
    bg_annulus=None,
    mask=None,
    table=None,
    min_ok_fraction: float = 0.5,
) -> "object":
    """对一组质心逐个测量形态参数。

    Parameters
    ----------
    data : 2D ndarray
        用于测量的图（通常是 Step 1 的 ``work_data``，**不要把点源扣掉后的图**传进来）。
    positions : (N, 2) array_like
        质心 ``(x, y)``，像素坐标。
    radii : 1D ndarray
        `CurveOfGrowth` / `RadialProfile` 的半径网格（像素，递增）。
    bg_annulus : (float, float), optional
        局部本底环 ``(r_in, r_out)``。默认取 ``(radii.max() + 1, radii.max() + 6)``，
        即**放在曲线范围之外**，以免把源自身的延展尾巴当背景扣掉。
    mask : 2D bool ndarray, optional
        坏像素掩膜（True = 忽略）。
    table : astropy Table, optional
        源检出表（如 `DAOStarFinder` 输出）。给出时会把 ``sharpness`` /
        ``roundness1`` / ``roundness2`` / ``peak`` / ``flux`` 一并带上作对比量。
    min_ok_fraction : float
        本底环内有效像素占比下限；低于此值判该源不可测。

    Returns
    -------
    astropy.table.Table
        每源一行。列见模块内 ``_BASE_COLUMNS``。不可测的源 ``ok=False``
        且 ``reason`` 给出原因，其余数值列为 NaN。
    """
    from astropy.table import Table
    from photutils.profiles import CurveOfGrowth, RadialProfile

    data = np.asarray(data, dtype=float)
    ny, nx = data.shape
    pos = np.atleast_2d(np.asarray(positions, dtype=float))
    if pos.shape[1] != 2:
        raise ValueError("positions 必须是 (N, 2) 的 (x, y)")
    radii = np.asarray(radii, dtype=float)
    if radii.ndim != 1 or radii.size < 3 or not np.all(np.diff(radii) > 0):
        raise ValueError("radii 必须是一维、递增、且至少 3 个点")
    r_max = float(radii.max())
    if bg_annulus is None:
        bg_annulus = (r_max + BG_ANNULUS_PAD[0], r_max + BG_ANNULUS_PAD[1])
    r_in, r_out = float(bg_annulus[0]), float(bg_annulus[1])
    if r_in <= r_max:
        logger.warning("bg_annulus 内半径 %.1f ≤ 曲线最大半径 %.1f，本底会被源自身污染", r_in, r_max)

    half = int(np.ceil(r_out)) + 1
    finite = np.isfinite(data) if mask is None else (np.isfinite(data) & ~mask)

    rows = []
    n_edge = n_nan = n_fit = 0
    for i, (x, y) in enumerate(pos):
        rec = {"x": float(x), "y": float(y), "ok": False, "reason": ""}
        xi, yi = int(round(x)), int(round(y))
        if (xi - half < 0) or (yi - half < 0) or (xi + half >= nx) or (yi + half >= ny):
            rec["reason"] = "edge"
            n_edge += 1
            rows.append(rec)
            continue
        sub = data[yi - half:yi + half + 1, xi - half:xi + half + 1]
        subm = finite[yi - half:yi + half + 1, xi - half:xi + half + 1]
        cx = cy = float(half)

        yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
        rr = np.hypot(xx - cx, yy - cy)
        ann = (rr >= r_in) & (rr <= r_out) & subm
        if ann.sum() < min_ok_fraction * np.pi * (r_out ** 2 - r_in ** 2):
            rec["reason"] = "nan_or_masked"
            n_nan += 1
            rows.append(rec)
            continue
        bkg = _sigma_clip_median(sub[ann])
        if not np.isfinite(bkg):
            rec["reason"] = "nan_or_masked"
            n_nan += 1
            rows.append(rec)
            continue

        cut = np.where(subm, sub - bkg, np.nan)
        try:
            cog = CurveOfGrowth(cut, (cx, cy), radii)
            prof = np.asarray(cog.profile, dtype=float)
        except Exception as exc:                       # noqa: BLE001
            rec["reason"] = f"cog_failed:{type(exc).__name__}"
            n_fit += 1
            rows.append(rec)
            continue

        total = float(prof[-1])
        rec.update(bkg=float(bkg), peak_sub=float(np.nanmax(cut)),
                   flux_r_max=total,
                   bkg_over_peak=float(bkg / np.nanmax(cut)) if np.nanmax(cut) > 0 else np.nan)
        if not np.isfinite(total) or total <= 0:
            rec.update(ok=False, reason="nonpositive_total")
            n_fit += 1
            rows.append(rec)
            continue

        ee = prof / total
        ee = np.maximum.accumulate(np.nan_to_num(ee, nan=0.0))   # 保证单调
        rec["ok"] = True
        for r in EE_RADII:
            rec[f"ee_{r:g}"] = float(np.interp(r, radii, ee))
        for f in EE_FRACS:
            rec[f"r_ee{int(f*100)}"] = float(np.interp(f, ee, radii))
        rec["ee_ratio"] = float(rec["ee_3"] / rec["ee_12"]) if rec.get("ee_12", 0) > 0 else np.nan

        try:
            rp = RadialProfile(cut, (cx, cy), radii)
            gf = rp.gaussian_fwhm
            rec["g_fwhm"] = float(gf.value) if hasattr(gf, "value") else float(gf)
            rec["g_amp"] = float(np.asarray(rp.gaussian_fit.parameters)[0])
        except Exception as exc:                       # noqa: BLE001
            rec["g_fwhm"] = np.nan
            rec["g_amp"] = np.nan
            rec["reason"] = f"gauss_failed:{type(exc).__name__}"

        # 最近邻距离（同列表内）
        d = np.hypot(pos[:, 0] - x, pos[:, 1] - y)
        d[i] = np.inf
        rec["nn_dist"] = float(d.min()) if d.size > 1 else np.nan
        rows.append(rec)

    if table is not None:
        for col in ("sharpness", "roundness1", "roundness2", "peak", "flux"):
            if col in table.colnames:
                for rec, val in zip(rows, np.asarray(table[col])):
                    rec[col] = float(val)

    out = Table(rows=rows)
    # 统一列序：标识 → 位置 → 质量 → 曲线 → 参照量
    head = ["x", "y", "ok", "reason", "nn_dist"]
    order = head + [c for c in out.colnames if c not in head]
    out = out[order]
    n_ok = int(np.sum(np.asarray(out["ok"])))
    logger.info("形态测量：%d/%d 成功（edge %d、nan %d、fit/负流量 %d）",
                n_ok, len(out), n_edge, n_nan, n_fit)
    return out


# ---------------------------------------------------------------------------
# 便捷：从检出表直接测量
# ---------------------------------------------------------------------------

def morphology_from_stars(data, stars, **kwargs):
    """`stars` 为 `DAOStarFinder` 输出表时的一步封装。"""
    if stars is None or len(stars) == 0:
        raise ValueError("检出表为空")
    pos = np.column_stack([np.asarray(stars["xcentroid"], float),
                           np.asarray(stars["ycentroid"], float)])
    return measure_source_morphology(data, pos, table=stars, **kwargs)


def main(argv=None) -> int:
    """CLI：对 FITS 图跑 DAOStarFinder 后逐源测形态（自测/单目标用）。"""
    import argparse
    from astropy.io import fits
    from astropy.stats import sigma_clipped_stats
    from photutils.detection import DAOStarFinder

    ap = argparse.ArgumentParser(description="逐源形态测量（photutils.profiles）")
    ap.add_argument("fits", type=Path, help="输入 FITS（未被点源扣除的图，如 *_scale_work_data.fits）")
    ap.add_argument("--out", type=Path, default=None, help="输出 CSV（默认 <fits>_morphology.csv）")
    ap.add_argument("--fwhm", type=float, default=3.0, help="DAOStarFinder 卷积核 FWHM（像素）")
    ap.add_argument("--threshold", type=float, default=10.0, help="检测阈值（× bg_rms）")
    ap.add_argument("--max-ellipticity", type=float, default=0.5)
    ap.add_argument("--r-max", type=float, default=20.0, help="曲线半径上限（像素）")
    ap.add_argument("--limit", type=int, default=0, help="只测前 N 个检出（测速用）")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = fits.getdata(args.fits).astype(float)
    _, med, rms = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
    stars = DAOStarFinder(fwhm=args.fwhm, threshold=args.threshold * rms,
                          roundlo=-args.max_ellipticity, roundhi=args.max_ellipticity,
                          sharplo=0.2, sharphi=1.0)(data - med)
    if stars is None or len(stars) == 0:
        logger.error("无检出")
        return 1
    logger.info("DAOStarFinder: %d 个检出（bg_rms=%.4f）", len(stars), rms)
    if args.limit:
        stars = stars[:args.limit]
    tbl = morphology_from_stars(data, stars,
                                radii=np.arange(1.0, args.r_max + 1.0, 1.0))
    out = args.out or args.fits.with_name(args.fits.stem + "_morphology.csv")
    tbl.write(out, format="csv", overwrite=True)
    logger.info("→ %s", out)
    cols = ["g_fwhm", "r_ee50", "r_ee90", "ee_3", "ee_12", "sharpness", "roundness1"]
    cols = [c for c in cols if c in tbl.colnames]
    ok = np.asarray(tbl["ok"])
    for c in cols:
        v = np.asarray(tbl[c], float)[ok]
        logger.info("  %-12s 中位=%8.3f  [%8.3f, %8.3f]", c,
                    np.nanmedian(v), np.nanpercentile(v, 5), np.nanpercentile(v, 95))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
