"""GLIMPSE 8μm image preprocessing: point source removal + noise estimation.

Uses à trous wavelet decomposition (watroo, B3 spline) to separate
compact point sources (stars, PSF ~2-10 px) from extended emission.
Point sources are detected on the finest wavelet scale w₁ and inpainted
with local median on the original image. A spatially adaptive noise map
is derived via 31×31 MAD on w₁.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage
from skimage.filters import median as sk_median
from skimage.morphology import disk
from watroo import AtrousTransform, B3spline

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger("hii_boundary.preprocess")


# ---------------------------------------------------------------------------
# 测光定标（Step 3b）：星表 → 零点 → 真实 8 µm 星等
# ---------------------------------------------------------------------------

# 孔径测光口径（Step 3b 定标用）
APERTURE_RADIUS_PX = 3.0       # 孔径半径（像素）≈ FWHM
ANNULUS_IN_PX = 6.0            # 本底环内半径（像素）
ANNULUS_OUT_PX = 9.0           # 本底环外半径（像素）
# 孔径测光零点常数（上述口径 + 1.2"/px GLIMPSE 8µm）：12 目标实测 15.391–15.448，
# 中值 15.420、标准差 0.017 mag，与 bg_rms / 视野大小无关。
# 仅在星表不可用、或匹配数 < catalog_min_matches 时回退使用。
# ⚠ 改变 APERTURE_RADIUS_PX（或 PSF/像素尺度）会改变该常数。
ZP0_APERTURE = 15.420
MATCH_RADIUS_PX = 2.0          # 检出 ↔ 星表 匹配半径（像素）

# ---------------------------------------------------------------------------
# 展源剔除（形态判据，DAO 检出侧）
# ---------------------------------------------------------------------------
# 依据：`work_spitzer/runs/2026-10-14-n131-morphology/`。在 N131 上以
# 「星表匹配 = 点源 / 未匹配 = 展源候选」作参照，`g_fwhm`（径向面亮度曲线的
# 高斯拟合 FWHM）与 `ee_ratio`（= ee_3/ee_12）的分离度 AUC 分别为 0.953 / 0.956
# （未匹配中位 16.9 px vs 匹配 3.4 px；ee_ratio 0.12 vs 0.72）。
# 阈值沿革（测试见 runs/2026-10-14-extended-reject）：
#   v1  ee_ratio < 0.20             → N131 剔 39（未匹配 18 / 匹配 21）
#   v2  或 r_ee50 > 5（已停用）      → N131 剔 69（未匹配 18 / 匹配 51）—— 误伤大
#   v3  ee_ratio < 0.25（当前）      → N131 剔 49（未匹配 18 / 匹配 31）
# 选 0.25 是为了把 N113 弧上亮结（ee_ratio 0.2177，擦边未过 0.20）纳入。
# ⚠ 只作用于 DAO 检出（Step 3 bright_mask / Step 8b refine）；`wavelet_mask`
#   分支产生的“碎片拼成 filament”形态一律拦不住 —— 那部分待后续处理。
EXT_REJECT_G_FWHM = 5.0        # 高斯拟合 FWHM 超过此值（像素）
EXT_REJECT_EE_RATIO = 0.25     # 且 ee_ratio 低于此值 → 判为展源
EXT_REJECT_R_EE50 = None       # 可选：r_ee50 超过此值也判为展源（默认 None = 停用）
EXT_REJECT_RADIUS = 2.0        # 被判为展源的源只给这个最小半径（保住星核、放开展源）
EXT_BRIGHT_OVERLAP = 0.5     # 展源候选与亮星盘并集重叠比例 ≥ 此值 → 豁免剔除（≤0 = 关闭）
RING_HOLE_MIN = 9
REMOVE_SMALL_COMPONENTS = 3
CLEANED_SMOOTH_FWHM = 2.0     # 最终 cleaned 图的高斯平滑 FWHM（px；<=0 = 关闭）   # 主流程：掩膜中 <N px 的连通域清除（None/<=0 = 关闭）
CATALOG_SWEEP_MAG_MAX = 11.0
CATALOG_SWEEP_FAINT_MAG = 8.5   # 星表扫描暗档：8.0mag ≥ 此值的源用 faint 半径（≤0 = 关闭）
CATALOG_SWEEP_FAINT_RADIUS = 3.0  # 暗档掩膜半径（px）  # 星表扫描：8.0mag ≤ 此值的 II/293 源全部盖章掩膜（<0 = 关闭）            # 环状连通域填补：洞像素 ≥ 此值且与 refine 盘重叠 → 填实（≤0 = 关闭）

# wavelet 侧（DBSCAN 聚类 + elongation）
WV_REJECT_EPS = 2.0            # DBSCAN 邻域距离（像素）
WV_REJECT_MIN_SAMPLES = 3      # DBSCAN 密度门槛
WV_REJECT_EE_RATIO = 0.276     # segment 中心集中度 ee_ratio 低于此值 → 判为展源
# 依据：runs/2026-10-16-wavelet-dbscan/ —— 以星表匹配作真值
# （matched=点源类 / unmatched=展源类，N131 5981 段 + N113 76 段），
# ee_ratio 的 AUC = 0.185（点源类中位 0.550 vs 展源类 0.179）；
# 阈值 0.276：N113 弧区丝 11/11 全召回（100%），N131 点源类误剔 31.2%。
# 对比过 elongation（AUC 0.819，但 100% 召回需 45.3% 误剔）、g_fwhm（0.570）、
# area（0.327）等 21 个参数，ee_ratio 在「100% 召回」约束下误伤最小。


def _load_glimpse_catalog(header, catalog_dir, name, shape=None):
    """读或下载 VizieR II/293（GLIMPSE I）天区星表，返回 (Table, cache_path)。命中缓存则不联网。"""
    from pathlib import Path as _P
    from astropy.table import Table
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales
    import astropy.units as u
    from astroquery.vizier import Vizier

    cache_dir = _P(catalog_dir) if catalog_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"{name}_II293.ecsv"
        if cache.is_file():
            logger.info("  photocal: 星表缓存命中 ← %s", cache.name)
            return Table.read(cache), str(cache)
    else:
        cache = None

    w = WCS(header)
    # 注意：header 可能已被上层剥掉 NAXIS1/NAXIS2（结构关键字清理）→ 优先用传入的数组形状
    if shape is not None:
        ny, nx = int(shape[0]), int(shape[1])
    else:
        ny, nx = int(header["NAXIS2"]), int(header["NAXIS1"])
    cen = w.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0)
    px_deg = float(np.mean(proj_plane_pixel_scales(w)))        # deg / pixel
    rad = (0.5 * np.hypot(nx, ny) * px_deg * 1.05) * u.deg     # 覆盖半径 + 5% 余量
    viz = Vizier(columns=["GLIMPSE", "RAJ2000", "DEJ2000", "C", "8.0mag"],
                 column_filters={"8.0mag": "<20"}, row_limit=200000)
    res = viz.query_region(cen, radius=rad, catalog="II/293")
    if not res:
        raise RuntimeError("VizieR II/293 查询返回空")
    tbl = res[0]
    logger.info("  photocal: 星表 II/293 命中 %d 个源（半径 %.3f°）", len(tbl), rad.to_value(u.deg))
    if cache is not None:
        tbl.write(cache, overwrite=True)
    return tbl, str(cache) if cache is not None else None


def _plot_photocal(fig_path, m_cal, m_cat, res, good, zp, a, b, info, name):
    """定标诊断图。

    左 panel：定标后星等 ``m_cal`` vs 星表 ``8.0mag``（含 1:1 线与自由斜率拟合线）
    右 panel：``m_cal − m_cat`` vs 星表 ``8.0mag``（含 0 线、±RMS 带，标注 ZP/slope/RMS/n）
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))

    ax[0].scatter(m_cal[good], m_cat[good], s=14, alpha=0.75, label="used")
    if (~good).any():
        ax[0].scatter(m_cal[~good], m_cat[~good], s=14, facecolors="none",
                      edgecolors="0.6", label="clipped")
    lo = float(np.nanmin(np.concatenate([m_cal[good], m_cat[good]])))
    hi = float(np.nanmax(np.concatenate([m_cal[good], m_cat[good]])))
    pad = 0.05 * (hi - lo)
    ax[0].plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, label="1:1")
    xs = np.linspace(lo, hi, 50)
    ax[0].plot(xs, a * xs + b, "r-", lw=1.2, label=f"fit: a={a:.3f}, b={b:.2f}")
    ax[0].set_xlabel("m_cal  (calibrated 8µm mag)")
    ax[0].set_ylabel("catalog 8.0mag")
    ax[0].set_title(f"{name} — photometric calibration (n={info.get('n_used', 0)})")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.25)

    rms = info.get("rms", float("nan"))
    ax[1].scatter(m_cat[good], res[good], s=14, alpha=0.75)
    if (~good).any():
        ax[1].scatter(m_cat[~good], res[~good], s=14, facecolors="none", edgecolors="0.6")
    ax[1].axhline(0.0, color="r", lw=1.2)
    ax[1].axhline(rms, color="r", ls=":", lw=1)
    ax[1].axhline(-rms, color="r", ls=":", lw=1)
    ax[1].set_xlabel("catalog 8.0mag")
    ax[1].set_ylabel("m_cal − m_cat  (mag)")
    ax[1].set_title(f"residual — ZP={zp:.3f}  slope={a:.3f}  RMS={rms:.3f}  "
                    f"n={info.get('n_used', 0)}/{info.get('n_matched', 0)}")
    ax[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(str(fig_path), dpi=140, bbox_inches="tight")
    plt.close(fig)


def _reject_extended_sources(data, x, y, *, g_fwhm_max=EXT_REJECT_G_FWHM,
                             ee_ratio_max=EXT_REJECT_EE_RATIO,
                             r_ee50_min=EXT_REJECT_R_EE50, radii=None):
    """形态判据：``g_fwhm`` 大 **且**（``ee_ratio`` 低 **或** ``r_ee50`` 大）⇒ 展源。

    - `g_fwhm_max` 为 ``None`` → 不用该条件；
    - `ee_ratio_max` / `r_ee50_min` 为 ``None`` → 不用该子条件（二者至少留一个）。
    - 任一必要量非有限（拟合失败/靠边）时**保守地不判**为展源。

    返回 ``(is_extended, info)``。测剖面用 ``py/source_morphology.py``。

    ⚠ 只能作用于**有点位可测**的检出（DAO 检出）；`wavelet_mask` 那种
    “许多小连通域拼成长条”的形态不在此覆盖范围内。
    """
    n = len(x)
    info = {"n_input": int(n), "n_measured": 0, "n_rejected": 0, "n_failed": int(n),
            "g_fwhm_max": None if g_fwhm_max is None else float(g_fwhm_max),
            "ee_ratio_max": None if ee_ratio_max is None else float(ee_ratio_max),
            "r_ee50_min": None if r_ee50_min is None else float(r_ee50_min),
            "rejected_xy": [], "rejected_g_fwhm": [], "rejected_ee_ratio": [],
            "rejected_r_ee50": [], "rejected_by": []}
    if n == 0:
        return np.zeros(0, dtype=bool), info
    try:
        from source_morphology import measure_source_morphology
    except ImportError as exc:                       # 缺模块 → 优雅跳过
        logger.warning("展源剔除：无法导入 source_morphology（%s）→ 跳过", exc)
        info["skipped"] = "import_failed"
        return np.zeros(n, dtype=bool), info

    tbl = measure_source_morphology(
        data, np.column_stack([np.asarray(x, float), np.asarray(y, float)]),
        **({} if radii is None else {"radii": radii}))
    g = np.asarray(tbl["g_fwhm"], float)
    er = np.asarray(tbl["ee_ratio"], float)
    r50 = np.asarray(tbl["r_ee50"], float)
    info["n_measured"] = int(np.sum(np.asarray(tbl["ok"], bool)))
    info["n_failed"] = int(n - info["n_measured"])

    cond_size = np.ones(n, dtype=bool) if g_fwhm_max is None else (
        np.isfinite(g) & (g > g_fwhm_max))
    sub_er = (np.zeros(n, dtype=bool) if ee_ratio_max is None else
              (np.isfinite(er) & (er < ee_ratio_max)))
    sub_r50 = (np.zeros(n, dtype=bool) if r_ee50_min is None else
               (np.isfinite(r50) & (r50 > r_ee50_min)))
    is_ext = cond_size & (sub_er | sub_r50)
    idx = np.where(is_ext)[0]
    info["n_rejected"] = int(len(idx))
    info["n_rejected_by_ee_ratio"] = int((is_ext & sub_er & ~sub_r50).sum())
    info["n_rejected_by_r_ee50"] = int((is_ext & sub_r50 & ~sub_er).sum())
    info["n_rejected_by_both"] = int((is_ext & sub_er & sub_r50).sum())
    info["rejected_xy"] = [[round(float(x[i]), 1), round(float(y[i]), 1)] for i in idx]
    info["rejected_g_fwhm"] = [round(float(g[i]), 2) for i in idx]
    info["rejected_ee_ratio"] = [round(float(er[i]), 3) for i in idx]
    info["rejected_r_ee50"] = [round(float(r50[i]), 2) for i in idx]
    return is_ext, info


def _disk_union_mask(disks, shape, exclude=None):
    """构建亮星盘并集 bool mask。

    Parameters
    ----------
    disks : list of (xc, yc, r)
        亮星盘集合（图像坐标，xc=列、yc=行）。
    shape : tuple
        输出 mask 形状 (ny, nx)。
    exclude : list of int or None
        排除的 disks 索引（Step 3：排除候选自身的盘）。

    Returns
    -------
    union : bool ndarray
    """
    keep = [i for i in range(len(disks))
            if exclude is None or i not in set(exclude)]
    union = np.zeros(shape, dtype=bool)
    if not keep:
        return union
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    for i in keep:
        xc, yc, r = disks[i]
        union |= (xx - xc) ** 2 + (yy - yc) ** 2 <= r * r
    return union


def _disk_overlap_fractions(obj_masks, disks, exclude=None):
    """计算每个对象（bool mask）与亮星盘并集的重叠比例 |O∩D|/|O|。

    Parameters
    ----------
    obj_masks : list of bool ndarray
        候选对象的像素掩膜。
    disks : list of (xc, yc, r)
        亮星盘集合（图像坐标，xc=列、yc=行）。
    exclude : list of int or None
        构建 Disk 并集时排除的 disks 索引（Step 3：排除候选自身的盘，
        否则候选必然被自身盘完全覆盖 → 豁免判定失效）。

    Returns
    -------
    fracs : ndarray of float
        每个对象的重叠比例；空对象记 0.0。
    """
    if not disks:
        return np.zeros(len(obj_masks), dtype=float)
    keep = [i for i in range(len(disks))
            if exclude is None or i not in set(exclude)]
    if not keep:
        return np.zeros(len(obj_masks), dtype=float)
    union = _disk_union_mask(disks, obj_masks[0].shape, exclude=exclude)
    fracs = np.zeros(len(obj_masks), dtype=float)
    for j, m in enumerate(obj_masks):
        n = int(m.sum())
        fracs[j] = float((m & union).sum()) / n if n else 0.0
    return fracs


def _fill_rings(point_source_mask, refine_disks_union, ring_hole_min):
    """环状连通域填补：被 refine 盘压住的掩膜洞填实。

    背景：wavelet 7b 判展源剔除 + ``spared_mask`` 保护会刺穿 refine 圆盘
    （「wavelet 判展源 vs refine 判点源」分歧时保护以刺孔方式裁决），
    形成环形掩膜 artifact。本函数把满足以下条件的洞填实：

    - 洞像素数 ≥ ``ring_hole_min``（≤0 = 关闭）；
    - 洞与 refine 圆盘并集 ``refine_disks_union`` 重叠
      （即 refine 确实在洞上有盘，保护把盘心剬掉了）。

    纯 wavelet 壳层小洞（无 refine 盘压洞）不填，保持原有「盖皮不盖纺」行为。

    Returns
    -------
    (mask, n_filled, filled_px) : (ndarray, int, int)
        填补后的掩膜（输入不变，返回副本）、填实的洞数、填补像素总数。
    """
    mask = np.array(point_source_mask, dtype=bool, copy=True)
    if ring_hole_min is None or ring_hole_min <= 0:
        return mask, 0, 0
    if refine_disks_union is None or not refine_disks_union.any():
        return mask, 0, 0
    filled = ndimage.binary_fill_holes(mask)
    holes = filled & ~mask
    if not holes.any():
        return mask, 0, 0
    lab_h, n_h = ndimage.label(holes)
    n_filled = 0
    filled_px = 0
    for i in range(1, n_h + 1):
        hole = lab_h == i
        if hole.sum() >= ring_hole_min and (hole & refine_disks_union).any():
            mask |= hole
            n_filled += 1
            filled_px += int(hole.sum())
    return mask, n_filled, filled_px


def _noise_fill_disk(data, mask, x, y, r, r_in=8, r_out=25, seed=20261020):
    """极亮星残斑终处置（PLAN-3）：掩膜盘内部用环带噪声合成量替换。

    new = mean(annulus) + std(annulus) * Gauss(0,1)，固定 seed 保证可复现。
    只替换盘内**已掩膜**像素（未掩膜像素可能是星云，不动）。
    Returns (data, n_filled)。
    """
    rng = np.random.default_rng(seed)
    h, w = data.shape
    yy, xx = np.mgrid[:h, :w]
    rr = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    ann = (rr >= r + r_in) & (rr <= r + r_in + r_out) & ~mask
    vals = data[ann]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 30:
        logger.warning("noise_fill: (%d,%d) 环带样本不足 %d → 跳过", x, y, len(vals))
        return data, 0
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    disk = (rr <= r) & mask
    n = int(disk.sum())
    data[disk] = mu + sd * rng.standard_normal(n)
    logger.info("noise_fill: (%d,%d) r=%d 盘内 %d px → μ=%.1f+σ=%.1f×Gauss (环带 %d 样本)",
                x, y, r, n, mu, sd, len(vals))
    return data, n


def _diffuse_fill(data, region, iters=800):
    """Laplace 迭代扩散：``region`` 内像素向边界收敛（边界固定）。

    用于人工掩膜的填充修正：wavelet 重建只阈值化 w1/w2，粗尺度源通量
    会在掩膜区留下平滑鼓包（N81 PLAN-3 实测）；扩散填充把掩膜区强制
    收敛到周边环境水平。data 就地修改。
    """
    m = region.astype(bool)
    if not m.any():
        return data
    out = data
    for _ in range(int(iters)):
        sm = (np.roll(out, 1, 0) + np.roll(out, -1, 0)
              + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 4.0
        out[m] = sm[m]
    return out


def _diffuse_fill_region(data, region, seed=20261020, iters=1500,
                         ring_in=3, ring_out=9, noise=True):
    """Laplace 扩散填充区域（以周边真实数据为边界）+ 可选噪声匹配。

    data 就地修改。噪声 σ 取自区域外 ring_in–ring_out px 环带，
    保证填充纹理与周围一致（避免"过度平滑圆盘"观感）。
    Returns (data, sd)。
    """
    from scipy import ndimage as ndi
    region = region.astype(bool)
    if not region.any():
        return data, 0.0
    bnd = ndi.binary_dilation(region) & ~region
    med = float(np.median(data[bnd])) if bnd.any() else 0.0
    data[region] = med
    for _ in range(int(iters)):
        sm = (np.roll(data, 1, 0) + np.roll(data, -1, 0)
              + np.roll(data, 1, 1) + np.roll(data, -1, 1)) / 4.0
        data[region] = sm[region]
    sd = 0.0
    if noise:
        ring = (ndi.binary_dilation(region, iterations=ring_out)
                & ~ndi.binary_dilation(region, iterations=ring_in) & ~region)
        if ring.any():
            # σ-clipped std：排除环带内亮源/结构，取纯噪声水平
            from astropy.stats import sigma_clipped_stats as _scs
            _, _, sd_clip = _scs(data[ring], sigma=3.0, maxiters=5)
            sd = float(sd_clip)
            rng = np.random.default_rng(seed)
            data[region] += rng.standard_normal(int(region.sum())) * sd
    return data, sd


def _mask_diffraction_spikes(point_source_mask, data, x, y, *,
                             r_in=45, r_out=250, n_theta=720,
                             snr=5.0, min_width_deg=0.5, extra_bg=62.0):
    """检测并掩膜极亮星的衍射尖峰（PLAN-3 逐样本开关）。

    以 (x, y) 为中心做极坐标采样：每个角度 bin 取径向强度中位数，
    超过「角向轮廓中位数 + snr·MAD」的连续角度区判为衍射条纹，
    对应楔形区域（r ∈ [r_in, r_out]）加入掩膜。

    Returns (mask, n_spikes, total_px, angles_deg)
    """
    h, w = data.shape
    x0, x1 = max(0, int(x - r_out) - 2), min(w, int(x + r_out) + 3)
    y0, y1 = max(0, int(y - r_out) - 2), min(h, int(y + r_out) + 3)
    cut = data[y0:y1, x0:x1].astype(float)
    cx, cy = x - x0, y - y0
    # 局部本底：切图边缘中位数（远离源与尖峰）
    edge = np.concatenate([cut[0, :], cut[-1, :], cut[:, 0], cut[:, -1]])
    bg = float(np.nanmedian(edge))

    th_deg = np.linspace(0.0, 360.0, n_theta, endpoint=False)
    r_grid = np.arange(r_in, r_out, 1.0)
    tt, rr = np.meshgrid(np.deg2rad(th_deg), r_grid)
    ys = cy + rr * np.sin(tt)
    xs = cx + rr * np.cos(tt)
    from scipy.ndimage import map_coordinates
    pol = map_coordinates(cut, [ys, xs], order=1, mode="constant", cval=np.nan) - bg
    # 统计量用 p99：尖峰角宽随 1/r 收缩，任一角度 bin 内尖峰只占少数半径，
    # median/p90 会稀释信号；p99 对"窄而亮"的条纹最敏感（N81 实测标定）
    prof = np.nanpercentile(pol, 99, axis=0)
    good = np.isfinite(prof)
    med = np.median(prof[good])
    mad = np.median(np.abs(prof[good] - med)) * 1.4826
    if mad <= 0:
        mad = np.std(prof[good]) + 1e-6
    thr_core = med + snr * mad          # 尖峰核心阈值
    thr_edge = med + 0.4 * snr * mad    # 邻域并入阈值（盖住内半径处较宽的条纹）
    is_spike = good & (prof > thr_core)
    is_near = good & (prof > thr_edge)

    # 连续角度区（含 0/360 环绕合并），宽度不足的丢弃
    idx = np.where(is_spike)[0]
    angles = []
    if len(idx):
        groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        if len(groups) > 1 and 0 in groups[0] and (n_theta - 1) in groups[-1]:
            groups[0] = np.concatenate([groups[-1] - n_theta, groups[0]])
            groups = groups[:-1]
        for g in groups:
            # 并入两侧 p99 > thr_edge 的邻域 bin（条纹在 r 小处角宽更大）
            lo, hi = g[0], g[-1]
            while is_near[(lo - 1) % n_theta] and (lo - 1) % n_theta not in idx:
                lo -= 1
            while is_near[(hi + 1) % n_theta] and (hi + 1) % n_theta not in idx:
                hi += 1
            width = (hi - lo + 1) * 360.0 / n_theta
            if width >= min_width_deg:
                angles.append((float(th_deg[lo % n_theta]),
                               float(th_deg[hi % n_theta])))
    if not angles:
        return point_source_mask, 0, 0, []

    yy, xx = np.mgrid[:h, :w]
    dx, dy = xx - x, yy - y
    rr_pix = np.sqrt(dx ** 2 + dy ** 2)
    th_pix = np.rad2deg(np.arctan2(dy, dx)) % 360.0
    spike_mask = np.zeros_like(point_source_mask, dtype=bool)
    for a0, a1 in angles:
        if a0 <= a1:
            in_w = (th_pix >= a0) & (th_pix <= a1)
        else:
            in_w = (th_pix >= a0) | (th_pix <= a1)
        spike_mask |= in_w & (rr_pix >= r_in) & (rr_pix <= r_out)
    spike_mask &= ~point_source_mask
    total = int(spike_mask.sum())
    logger.info("衍射尖峰掩膜: %d 条条纹（角度 %s），遮蔽 %d px",
                len(angles), [(round(a0, 1), round(a1, 1)) for a0, a1 in angles], total)
    out = point_source_mask | spike_mask
    return out, len(angles), total, angles


def _aperture_photometry(data, x, y, ap_radius=APERTURE_RADIUS_PX,
                         ann_in=ANNULUS_IN_PX, ann_out=ANNULUS_OUT_PX):
    """对给定质心做孔径测光（局部本底取环形中值），返回 (flux, m_inst, valid)。

    ⚠ 不要用 ``DAOStarFinder`` 返回的 ``flux`` 做测光定标：它的定义是
    「卷积峰密度 ÷ 有效检测阈值」（``threshold_eff = threshold × kernel.relerr``），
    是阈值归一化的检测统计量，因而 ∝ 1/bg_rms，**不是仪器流量**。
    本函数给出真正的孔径流量（数据单位 × 像素²，已扣局部本底）。

    valid：星点完全落在图内（含本底环）、流量有限且为正、孔径无缺失像素。
    """
    from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats
    from astropy.stats import SigmaClip

    data = np.asarray(data, dtype=float)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    finite = np.isfinite(data)
    work = np.where(finite, data, 0.0)          # NaN 占位（由 mask 排除）
    pos = np.column_stack([x, y])

    ap = CircularAperture(pos, r=ap_radius)
    ann = CircularAnnulus(pos, r_in=ann_in, r_out=ann_out)

    ap_stats = ApertureStats(work, ap, mask=~finite)
    ap_sum = np.asarray(ap_stats.sum, dtype=float)
    ap_area = np.asarray(ap_stats.sum_aper_area.value, dtype=float)
    bkg = np.asarray(
        ApertureStats(work, ann, mask=~finite,
                      sigma_clip=SigmaClip(sigma=3.0, maxiters=5)).median,
        dtype=float)

    flux = ap_sum - bkg * ap.area
    with np.errstate(divide="ignore", invalid="ignore"):
        m_inst = -2.5 * np.log10(flux)

    ny, nx = data.shape
    inside = ((x >= ann_out) & (y >= ann_out)
              & (x <= nx - 1 - ann_out) & (y <= ny - 1 - ann_out))
    valid = inside & np.isfinite(flux) & (flux > 0) & (ap_area > 0.99 * ap.area)
    return flux, m_inst, valid


def _photometric_calibration(stars, data, header, figure_path, catalog_dir, name,
                             min_matches, shape=None,
                             ap_radius=APERTURE_RADIUS_PX,
                             ann_in=ANNULUS_IN_PX, ann_out=ANNULUS_OUT_PX):
    """Step 3b：孔径测光 → 星表零点 → 真实 8µm 星等。

    ``data`` 必须是 DAOStarFinder 检出所用的同一幅图（Step 1 的 ``work_data``）。
    返回 (m_true, info)：m_true 为**所有**检出源在该孔径口径下的定标后星等。
    info 含 zp / slope / intercept / rms / n_matched / n_used / n_aperture /
    source / fallback / cache / 孔径口径，供 manifest 记录。
    """
    from astropy.coordinates import SkyCoord
    from astropy.stats import sigma_clip
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    info = {"zp": None, "slope": None, "intercept": None, "rms": None,
            "n_matched": 0, "n_used": 0, "n_aperture": 0,
            "source": None, "fallback": None, "cache": None,
            "ap_radius": float(ap_radius), "ann_in": float(ann_in),
            "ann_out": float(ann_out)}

    x = np.asarray(stars["xcentroid"], dtype=float)
    y = np.asarray(stars["ycentroid"], dtype=float)
    flux, m_inst, valid = _aperture_photometry(data, x, y, ap_radius, ann_in, ann_out)
    info["n_aperture"] = int(np.sum(valid))

    zp = None
    if header is not None:
        try:
            tbl, cache_path = _load_glimpse_catalog(header, catalog_dir, name, shape)
            info["cache"] = cache_path
        except Exception as exc:                       # 网络/查询失败 → 回退
            logger.warning("  photocal: 星表获取失败（%s）→ 回退固定零点", exc)
            tbl = None
        if tbl is not None and len(tbl) > 0:
            w = WCS(header)
            xy = w.pixel_to_world(x, y)
            cat = SkyCoord(np.asarray(tbl["RAJ2000"], float),
                           np.asarray(tbl["DEJ2000"], float), unit="deg")
            idx, sep, _ = xy.match_to_catalog_sky(cat)
            px_scale = float(np.mean(proj_plane_pixel_scales(w))) * 3600.0    # arcsec/px
            ok = valid & (sep.arcsec / px_scale < MATCH_RADIUS_PX)
            best = {}
            for i in np.where(ok)[0]:
                j = int(idx[i])
                if j not in best or flux[i] > flux[best[j]]:
                    best[j] = i
            keep = np.array(sorted(best.values()), dtype=int)
            info["n_matched"] = int(len(keep))
            if len(keep) >= min_matches:
                m_cat = np.asarray(tbl["8.0mag"], float)[idx[keep]]
                # 先在斜率=1 的假设下定 ZP（对 m_cat − m_inst 做 σ-clip 取中值）
                d0 = m_cat - m_inst[keep]
                good = ~sigma_clip(d0, sigma=3.0, maxiters=5, masked=True).mask
                zp = float(np.median(d0[good]))
                m_cal = m_inst[keep] + zp                     # 定标后星等
                res = m_cal - m_cat                           # 定标后残差（中值≈0）
                a, b = np.polyfit(m_cal[good], m_cat[good], 1)
                info.update(zp=zp, n_used=int(np.sum(good)), source="catalog",
                            slope=float(a), intercept=float(b),
                            rms=float(np.std(res[good], ddof=1)) if np.sum(good) > 1 else float("nan"))
                if figure_path is not None:
                    try:
                        _plot_photocal(figure_path, m_cal, m_cat, res, good, zp, a, b, info, name)
                        logger.info("  photocal: 定标图 → %s", str(figure_path).split("/")[-1])
                    except Exception as exc:
                        logger.warning("  photocal: 出图失败（%s）", exc)
                logger.info("  photocal: ZP=%.3f  slope=%.3f  RMS=%.3f  n=%d/%d (孔径有效 %d/%d)",
                            zp, a, info["rms"], info["n_used"], info["n_matched"],
                            info["n_aperture"], len(x))
            else:
                info["source"] = "catalog_too_few"
    if zp is None:
        zp = ZP0_APERTURE
        info.update(zp=zp, fallback="fixed_zp",
                    source=(info["source"] or "no_catalog"))
        logger.warning("  photocal: 匹配不足/无星表 → 固定零点 ZP=%.3f", zp)
    return m_inst + zp, info


def preprocess_glimpse_image(
    data: np.ndarray,
    n_scales: int = 5,
    sigma_threshold: float = 3.0,
    max_area: int = 200,
    mad_window: int = 101,
    sigma_stride: int = 10,
    detection_threshold: float = 3.0,
    max_ellipticity: float = 0.3,
    bright_mask_radius_max: int = 35,
    bright_mask_radius_min: int = 3,
    peak_threshold_low: float = 1000.0,
    peak_threshold_high: float = 2000.0,
    peak_sigma_low: float | None = None,
    peak_sigma_high: float | None = None,
    flux_low: float | None = None,
    flux_high: float | None = None,
    photocal: bool = False,
    mag_low: float = 4.75,
    mag_high: float = 5.80,
    header=None,
    catalog_dir: str | None = None,
    catalog_name: str | None = None,
    photocal_figure: str | None = None,
    catalog_min_matches: int = 5,
    photocal_ap_radius: float = APERTURE_RADIUS_PX,
    photocal_ann_in: float = ANNULUS_IN_PX,
    photocal_ann_out: float = ANNULUS_OUT_PX,
    extended_reject: bool = True,
    extended_reject_gfwhm: float = EXT_REJECT_G_FWHM,
    extended_reject_ee_ratio: float = EXT_REJECT_EE_RATIO,
    extended_reject_r_ee50: float = EXT_REJECT_R_EE50,
    extended_reject_radius: float = EXT_REJECT_RADIUS,
    ext_reject_bright_overlap: float = EXT_BRIGHT_OVERLAP,
    wavelet_reject: bool = True,
    wavelet_reject_eps: float = WV_REJECT_EPS,
    wavelet_reject_min_samples: int = WV_REJECT_MIN_SAMPLES,
    wavelet_reject_ee_ratio: float = WV_REJECT_EE_RATIO,
    peak_radius_low: float = 5.0,
    peak_radius_mid: float = 10.0,
    peak_radius_high: float = 40.0,
    refine_radius: float = 10.0,
    ring_min_area: int = 5,
    ring_max_area: int = 1000,
    bright_fill_method: str = "biharmonic",
    bright_fill_expand: int = 3,
    bright_fill_outlier_sigma: float = 3.0,
    n_inpaint_iters: int = 10,
    inpaint_lambda_w1: float = 0.3,
    inpaint_lambda_w2: float = 0.3,
    n_refine_iters: int = 1,
    refine_detection_threshold: float = 2.5,
    ring_hole_min: int = RING_HOLE_MIN,
    catalog_sweep_mag_max: float = CATALOG_SWEEP_MAG_MAX,
    catalog_sweep_faint_mag: float = CATALOG_SWEEP_FAINT_MAG,
    catalog_sweep_faint_radius: float = CATALOG_SWEEP_FAINT_RADIUS,
    manual_disks: list | None = None,      # 人工盖章 [[x,y,r],...]（PLAN-3 逐样本，默认 None）
    manual_grow: list | None = None,       # 人工扩径 [[x,y,dr],...]：就近掩膜连通域膨胀 dr px
    manual_inpaint_mode: str | None = None,  # "diffuse" = 人工掩膜增量区做 Laplace 扩散填充
    noise_fill: dict | None = None,          # 残斑终处置 {"x","y","r","seed"}（PLAN-3）
    manual_unmask_rect: list | None = None,  # 去掩膜 [[x0,x1,y0,y1],...]：矩形内最大 2 个连通域整体移除
    manual_shrink_disk: list | None = None,  # 缩径 [[x,y,r_keep,r_clear],...]：去掉 r_keep<r<=r_clear 环带掩膜
    radius_overrides: list | None = None,    # Step3 半径覆盖 [[x,y,r],...]：匹配位置(<2px)的源强制半径（PLAN-3）
    remove_small_components: int | None = REMOVE_SMALL_COMPONENTS,
    cleaned_smooth_fwhm: float = CLEANED_SMOOTH_FWHM,  # 最终 cleaned 高斯平滑 FWHM（px）  # 掩膜中 <N px 连通域清除（主流程默认 3）
    spike_mask: dict | None = None,        # 衍射尖峰掩膜 {"x","y","r_in","r_out","snr"}（PLAN-3）
    debug_scales: bool = True,
    output_dir: str | Path | None = None,
    debug_prefix: str | None = None,
) -> dict:
    """Remove point sources and estimate noise from GLIMPSE 8μm image.

    Uses photutils segmentation for bright source detection (ellipticity-filtered),
    biharmonic inpainting for bright source filling, and wavelet iterative
    soft-thresholding inpainting for final point source removal.

    Parameters
    ----------
    data : np.ndarray
        2D float64 input image.
    n_scales : int
        A trous decomposition levels (default 5, covers ~2 to 32 px).
    sigma_threshold : float
        Detection threshold on w1 in units of sigma_local.
    max_area : int
        Maximum connected area in pixels for a point source.
    mad_window : int
        Sliding MAD window size in pixels.
    sigma_stride : int
        Sparse grid stride for sigma_map computation (px). Larger = faster
        but coarser. Default 10.
    detection_threshold : float
        photutils segmentation detection threshold in sigma units.
    max_ellipticity : float
        Maximum roundness for bright sources (0=circular, used as DAOStarFinder roundlo/roundhi).
    bright_mask_radius_max : int
        Maximum mask radius cap in pixels.
    bright_mask_radius_min : int
        Minimum mask radius floor in pixels.
    peak_threshold_low : float
        Peak threshold between low and mid bins. Default 1000.0.
    peak_threshold_high : float
        Peak threshold between mid and high bins. Default 2000.0.
    peak_radius_low : float
        Mask radius for sources with peak < peak_threshold_low.
        Default 5.0 px.
    peak_radius_mid : float
        Mask radius for peak_threshold_low ≤ peak < peak_threshold_high.
        Default 10.0 px.
    peak_radius_high : float
        Mask radius for peak ≥ peak_threshold_high. Default 40.0 px.
    refine_radius : float
        Mask radius for all refine (Step 8b) sources. Default 10.0 px.
    ring_min_area : int
        Minimum hole area for negative ring detection. 0 = disabled.
    ring_max_area : int
        Maximum hole area for negative ring detection (excludes large diffuse structures).
    bright_fill_method : str
        Bright source fill method: "biharmonic" (default) or "bg_noise".
    bright_fill_expand : int
        For "bg_noise": pixels to dilate mask for background annulus. Default 3.
    bright_fill_outlier_sigma : float
        For "bg_noise": sigma threshold for outlier removal in annulus. Default 3.0.
    n_inpaint_iters : int
        Number of wavelet iterative soft-thresholding inpainting iterations.
    inpaint_lambda_w1 : float
        Fraction of |w1| removed per inpainting iteration (default 0.3 = 30%).
    inpaint_lambda_w2 : float
        Fraction of |w2| removed per inpainting iteration (default 0.3).
    n_refine_iters : int
        Number of refine iterations: re-run DAOStarFinder on cleaned image
        to catch residual bright sources, then re-inpaint (default 1).
    refine_detection_threshold : float
        DAOStarFinder detection threshold for refine (× rms_clean). Lower
        than initial detection_threshold because residuals are dimmer.
        Default 3.0.
    photocal : bool
        If True, bin bright-source mask radii by catalog-calibrated true 8 µm
        magnitudes (VizieR II/293). Requires ``header`` (WCS). Instrumental
        fluxes come from **aperture photometry** (``photocal_ap_radius`` +
        annulus background), never from ``DAOStarFinder.flux`` (that column is a
        threshold-normalised detection statistic). The zero point is solved per
        image against the catalog; fails back to ``ZP0_APERTURE``.
    photocal_ap_radius : float
        Circular aperture radius in pixels for calibration photometry
        (default 3.0 ≈ FWHM).
    photocal_ann_in : float
        Local background annulus inner radius in pixels (default 6.0).
    photocal_ann_out : float
        Local background annulus outer radius in pixels (default 9.0).
    debug_scales : bool
        If True, save all à trous decomposition scales as FITS files.
    output_dir : str or Path, optional
        Directory for debug FITS output.

    Returns
    -------
    dict
        Dictionary with keys:
        - cleaned_data : np.ndarray — point-source-free image
        - sigma_map : np.ndarray — spatially adaptive noise map
        # bg_map removed — no longer computed
        - point_source_mask : np.ndarray — boolean mask, True = point source
        - bright_mask : np.ndarray — photutils-detected bright source mask
        - w1_precleaned : np.ndarray — pre-cleaned (biharmonic-filled) w1 wavelet scale
        - n_sources : int — total number of detected point sources
    """
    # ── Shared utilities ──
    def _soft_threshold(arr, lam):
        return np.sign(arr) * np.maximum(np.abs(arr) - lam, 0)
    yy, xx = np.ogrid[:data.shape[0], :data.shape[1]]

    # ── Validate debug output early ──
    if debug_scales and output_dir is None:
        raise ValueError("output_dir is required when debug_scales=True")
    if debug_scales:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: negative value handling ──
    data_min = float(np.min(data))
    shifted = data_min <= 0
    if shifted:
        offset = -data_min + 1.0
        work_data = data + offset
    else:
        offset = 0.0
        work_data = data.copy()

    # ── Save original for reference ──
    original_work = work_data.copy()

    # ── Step 2: à trous on original → save w1 for later sigma_map ──
    transform = AtrousTransform(B3spline)
    coeffs_orig = transform(work_data, level=n_scales)
    w1_orig = coeffs_orig.data[0]
    selem = disk(mad_window // 2)

    # ── Step 3: DAOStarFinder bright source detection ──
    from photutils.detection import DAOStarFinder
    from astropy.stats import sigma_clipped_stats

    _, median_bg, bg_rms = sigma_clipped_stats(work_data, sigma=3.0, maxiters=5)
    abs_threshold = bg_rms * detection_threshold
    logger.debug("Background: median=%.2f, RMS=%.4f, threshold=%dx=%.2f",
                 median_bg, bg_rms, detection_threshold, abs_threshold)

    finder = DAOStarFinder(
        fwhm=3.0,
        threshold=abs_threshold,
        roundlo=-max_ellipticity,
        roundhi=max_ellipticity,
        sharplo=0.2,
        sharphi=1.0,
    )
    stars = finder(work_data - median_bg)
    bright_mask = np.zeros(work_data.shape, dtype=bool)
    _photocal_info = None
    _ext_info = None
    spared_mask = None                                  # Step 7b 填充：wavelet 剔除的保护像素
    bright_disks = None                                 # Step 3 填充：亮星盘 (xc,yc,r) 列表
    if stars is not None and len(stars) > 0:
        xs = np.round(stars['xcentroid']).astype(int)
        ys = np.round(stars['ycentroid']).astype(int)
        peaks = stars['peak']

        # Brightness binning for mask radius.
        # 三种口径（优先级 photocal > flux > sigma > 绝对）：
        #   photocal   ：星表定标后的真实 8µm 星等 m_true（绝对、跨目标可迁移）
        #   sigma      ：s = peak / bg_rms（相对本底噪声）
        #   flux       ：DAOStarFinder 的 flux 列
        #   绝对（旧） ：peak 直接与 MJy/sr 阈值比较（向后兼容）
        use_photocal = bool(photocal) and header is not None
        use_flux = (not use_photocal) and flux_low is not None and flux_high is not None
        use_sigma = (not use_photocal) and (not use_flux) and \
            peak_sigma_low is not None and peak_sigma_high is not None
        if use_photocal:
            _fig = photocal_figure or (
                str(Path(output_dir) / f"{debug_prefix}_photocal.png")
                if (output_dir is not None and debug_prefix) else None)
            _catdir = catalog_dir or (
                str(Path(output_dir) / "catalogs") if output_dir is not None else None)
            _cname = catalog_name or debug_prefix or "target"
            m_true, _photocal_info = _photometric_calibration(
                stars, work_data, header, _fig, _catdir, _cname, catalog_min_matches,
                shape=work_data.shape,
                ap_radius=photocal_ap_radius, ann_in=photocal_ann_in,
                ann_out=photocal_ann_out)
            radii = np.full(len(xs), peak_radius_low, dtype=float)
            radii[m_true < mag_high] = peak_radius_mid
            radii[m_true < mag_low] = peak_radius_high
            radii = np.clip(radii, bright_mask_radius_min, bright_mask_radius_max).astype(int)
            n_low = int(np.sum(m_true >= mag_high))
            n_mid = int(np.sum((m_true >= mag_low) & (m_true < mag_high)))
            n_high = int(np.sum(m_true < mag_low))
            logger.info(
                "DAOStarFinder(photocal): %d bright stars, m_true≥%.2f:%d r=%.0f, "
                "%.2f≤m_true<%.2f:%d r=%.0f, m_true<%.2f:%d r=%.0f "
                "(ZP=%.3f, src=%s, radius %d-%d px)",
                len(stars), mag_high, n_low, peak_radius_low,
                mag_low, mag_high, n_mid, peak_radius_mid,
                mag_low, n_high, peak_radius_high,
                _photocal_info.get("zp", float("nan")), _photocal_info.get("source"),
                radii.min(), radii.max())
        if use_photocal:
            pass
        elif use_flux:
            # 相对口径之二：用 DAOStarFinder 的 flux（= 卷积峰/有效阈值 ≈ 局部噪声归一化亮度）
            s_peak = np.asarray(stars['flux'], dtype=float)
            t_lo, t_hi = float(flux_low), float(flux_high)
        elif use_sigma:
            s_peak = peaks / bg_rms
            t_lo, t_hi = float(peak_sigma_low), float(peak_sigma_high)
        else:
            s_peak = peaks
            t_lo, t_hi = peak_threshold_low, peak_threshold_high
        if not use_photocal:
            radii = np.full(len(xs), peak_radius_low, dtype=float)
            radii[(s_peak >= t_lo) & (s_peak < t_hi)] = peak_radius_mid
            radii[s_peak >= t_hi] = peak_radius_high
            radii = np.clip(
                radii, bright_mask_radius_min, bright_mask_radius_max,
            ).astype(int)

            n_low = int(np.sum(s_peak < t_lo))
            n_mid = int(np.sum((s_peak >= t_lo) & (s_peak < t_hi)))
            n_high = int(np.sum(s_peak >= t_hi))

        # ── 半径覆盖（PLAN-3 逐样本）：指定位置的源强制半径 ──
        # 典型用例：某亮星 45px 分档过大，个别指定 15px 等。匹配半径 2px。
        if radius_overrides:
            for _ox, _oy, _or in radius_overrides:
                _d2 = (np.asarray(xs, float) - float(_ox)) ** 2 + (
                    np.asarray(ys, float) - float(_oy)) ** 2
                _hits = np.where(_d2 <= 4.0)[0]
                for _h in _hits:
                    radii[_h] = int(_or)
                if len(_hits):
                    logger.info("radius_override: (%s,%s) → r=%s 命中 %d 个源",
                                _ox, _oy, _or, len(_hits))
                else:
                    logger.warning("radius_override: (%s,%s) 2px 内无源 → 未生效",
                                   _ox, _oy)

        # 亮星盘集合（分档半径、降级前）——供 7b/8b 豁免判定复用
        bright_disks = [(float(x), float(y), float(r))
                        for x, y, r in zip(xs, ys, radii)]

        # ── 展源剔除（形态判据；仅作用于 DAO 检出，见 EXT_REJECT_* 注释）──
        if extended_reject:
            is_ext, _ext_step3 = _reject_extended_sources(
                work_data, np.asarray(stars['xcentroid'], float),
                np.asarray(stars['ycentroid'], float),
                g_fwhm_max=extended_reject_gfwhm,
                ee_ratio_max=extended_reject_ee_ratio,
                r_ee50_min=extended_reject_r_ee50)
            _ext_info = {"step3": _ext_step3}
            if is_ext.any():
                # 亮星盘豁免：与**其他**亮星盘并集重叠 ≥ 阈值者不剔除
                # （排除自身盘：否则每个候选都被自身盘覆盖，豁免判定失效）
                idx_e = np.where(is_ext)[0]
                exempt_e = np.zeros(len(idx_e), dtype=bool)
                if ext_reject_bright_overlap > 0 and bright_disks:
                    yy3, xx3 = np.mgrid[:work_data.shape[0], :work_data.shape[1]]
                    own = [(xx3 - float(xs[i])) ** 2 + (yy3 - float(ys[i])) ** 2
                           <= float(radii[i]) ** 2 for i in idx_e]
                    fr = _disk_overlap_fractions(own, bright_disks,
                                                 exclude=idx_e.tolist())
                    exempt_e = fr >= ext_reject_bright_overlap
                exempt = np.zeros(len(xs), dtype=bool)
                exempt[idx_e] = exempt_e
                radii = np.asarray(radii, dtype=float).copy()
                radii[is_ext & ~exempt] = extended_reject_radius
                radii = np.clip(radii, bright_mask_radius_min,
                                bright_mask_radius_max).astype(int)
                logger.info(
                    "展源剔除：%d/%d 个 DAO 检出判为展源"
                    "（g_fwhm>%s 且 [ee_ratio<%s 或 r_ee50>%s]） → 半径降为 %.0f px%s",
                    int(is_ext.sum()), len(xs), extended_reject_gfwhm,
                    extended_reject_ee_ratio, extended_reject_r_ee50,
                    extended_reject_radius,
                    f"，亮星盘豁免 {int(exempt_e.sum())} 个"
                    if exempt_e.any() else "")
                if exempt_e.any() and _ext_info is not None:
                    _ext_info["step3"]["n_exempted"] = int(exempt_e.sum())

        for xc, yc, r in zip(xs, ys, radii):
            if 0 <= yc < work_data.shape[0] and 0 <= xc < work_data.shape[1]:
                rr = np.sqrt((xx - xc) ** 2 + (yy - yc) ** 2)
                bright_mask |= rr <= r
        _unit = "flux" if use_flux else ("σ" if use_sigma else "MJy/sr")
        if not use_photocal:
            logger.info(
                "DAOStarFinder: %d bright stars, peak<%.0f%s:%d r=%.0f, %.0f≤peak<%.0f%s:%d r=%.0f, "
                "peak≥%.0f%s:%d r=%.0f (radius %d-%d px, thr=%.2f, roundness≤%.1f)",
                len(stars),
                t_lo, _unit, n_low, peak_radius_low,
                t_lo, t_hi, _unit, n_mid, peak_radius_mid,
                t_hi, _unit, n_high, peak_radius_high,
                radii.min(), radii.max(), abs_threshold, max_ellipticity,
            )
    else:
        logger.info("DAOStarFinder: no bright stars found (thr=%.2f)", abs_threshold)

    # ── Step 4: fill bright sources ──
    if bright_mask.any():
        if bright_fill_method == "bg_noise":
            # Per-component background+noise fill
            labeled, n_comp = ndimage.label(bright_mask)
            fill_data = work_data.copy()
            rng = np.random.default_rng()
            for comp_id in range(1, n_comp + 1):
                comp_mask = labeled == comp_id
                # Expand to define annulus
                dilated = ndimage.binary_dilation(
                    comp_mask, structure=np.ones((3, 3), dtype=bool),
                    iterations=bright_fill_expand,
                )
                annulus = dilated & ~comp_mask
                annulus_vals = work_data[annulus]
                if len(annulus_vals) >= 5:
                    # Sigma-clip outliers
                    med = float(np.median(annulus_vals))
                    std = float(np.std(annulus_vals))
                    clipped = annulus_vals[
                        np.abs(annulus_vals - med) < bright_fill_outlier_sigma * std
                    ]
                    if len(clipped) >= 3:
                        med = float(np.median(clipped))
                        std = float(np.std(clipped))
                else:
                    med = float(np.median(work_data[~bright_mask]))
                    std = float(np.std(work_data[~bright_mask]))
                # Fill with background + noise
                n_pix = comp_mask.sum()
                fill_data[comp_mask] = med + rng.normal(0.0, max(std, 1e-6), n_pix)
            work_data = fill_data
            logger.info("bg+noise filled %d bright sources (%d px), expand=%d, outlier_sigma=%.1f",
                        n_comp, bright_mask.sum(), bright_fill_expand, bright_fill_outlier_sigma)
        else:
            from skimage.restoration import inpaint_biharmonic
            work_data = inpaint_biharmonic(work_data.astype(np.float64), bright_mask)
            logger.info("Biharmonic inpainted %d bright source pixels", bright_mask.sum())
    else:
        logger.info("No bright sources to inpaint")

    # ── Step 5: à trous on pre-cleaned data (for detection) ──
    coeffs = transform(work_data, level=n_scales)
    w_scales = [coeffs.data[j] for j in range(n_scales)]
    w1 = w_scales[0].copy()
    w2 = w_scales[1]

    # ── Debug: save scales with prefix ──
    if debug_scales:
        _pfx = f"{debug_prefix}_" if debug_prefix else ""
        scale_names = [f"w{j+1}" for j in range(n_scales)] + [f"c{n_scales}"]
        for nm, arr in zip(scale_names, coeffs.data):
            fpath = out_dir / f"{_pfx}scale_{nm}.fits"
            fits.writeto(str(fpath), arr.astype(np.float32), overwrite=True)
        fits.writeto(str(out_dir / f"{_pfx}scale_precleaned.fits"),
                     work_data.astype(np.float32), overwrite=True)
        fits.writeto(str(out_dir / f"{_pfx}scale_work_data.fits"),
                     original_work.astype(np.float32), overwrite=True)
        logger.info("Saved %d wavelet scales + precleaned + work_data to %s",
                    n_scales + 2, out_dir)

    # ── Step 6: σ_local on pre-cleaned w1/w2 (for detection only) ──
    w1_med = sk_median(w1, selem)
    sigma_local_w1 = 1.4826 * sk_median(np.abs(w1 - w1_med), selem)
    w2_med = sk_median(w2, selem)
    sigma_local_w2 = 1.4826 * sk_median(np.abs(w2 - w2_med), selem)

    # ── Step 7: w1 + w2 joint point source detection ──
    candidates_w1 = np.abs(w1) > sigma_threshold * sigma_local_w1
    candidates_w2 = np.abs(w2) > 5.0 * sigma_local_w2
    candidates_wavelet = candidates_w1 | candidates_w2
    if candidates_wavelet.any():
        labeled_w, n_labels_w = ndimage.label(candidates_wavelet)
        label_ids_w = np.arange(1, n_labels_w + 1)
        areas_w = ndimage.sum(
            np.ones_like(candidates_wavelet, dtype=np.int32), labeled_w, label_ids_w,
        )
        wavelet_mask = np.isin(labeled_w, label_ids_w[areas_w <= max_area])

        # ── Step 7b: wavelet 侧展源剔除（DBSCAN 聚类 + elongation 判据）──
        # 背景：N113 的 mask 82.5% 来自本分支 —— 候选被 σ_local 的自适应行为
        # 切成 ≤max_area 的碎片，在并集里拼成 filament；碎片尺度与点源重叠，
        # 逐碎片无法区分。因此把候选像素**打散**后用 DBSCAN 密度聚类重组为
        # segment，再用 photutils.segmentation.SourceCatalog 直接从 segment
        # 像素分布测 elongation（长短轴比），≥阈值者判为展源、整个 segment
        # 不参与掩膜。孤立候选（noise）不在任何 segment 内 → 保留原行为。
        # 依据：runs/2026-10-16-wavelet-dbscan/（elongation AUC 0.819；
        # 工作点 1.69：N113 召回 80% / N131 误剔 30.6%）。
        if wavelet_reject and wavelet_mask.any():
            from sklearn.cluster import DBSCAN
            from photutils.segmentation import SourceCatalog, SegmentationImage

            wys_w, wxs_w = np.where(wavelet_mask)
            pts_w = np.column_stack([wxs_w, wys_w]).astype(float)
            lab_w = DBSCAN(eps=wavelet_reject_eps,
                           min_samples=wavelet_reject_min_samples).fit(pts_w).labels_
            n_seg_w = len(set(lab_w)) - (1 if -1 in lab_w else 0)
            seg_img_w = np.zeros(wavelet_mask.shape, dtype=np.int32)
            for k in range(n_seg_w):
                pts_k = lab_w == k
                seg_img_w[wys_w[pts_k].astype(int),
                          wxs_w[pts_k].astype(int)] = k + 1
            cat_w = SourceCatalog(original_work, SegmentationImage(seg_img_w))
            com_w = np.asarray(ndimage.center_of_mass(seg_img_w > 0, seg_img_w,
                                                      np.arange(1, n_seg_w + 1)))
            from source_morphology import measure_source_morphology as _msm
            prof_w = _msm(original_work, np.column_stack([com_w[:, 1], com_w[:, 0]]))
            ee_w = np.asarray(prof_w["ee_ratio"], float)
            ok_w = np.asarray(prof_w["ok"], bool)

            drop_ids = np.where(ok_w & np.isfinite(ee_w)
                                & (ee_w < wavelet_reject_ee_ratio))[0] + 1
            info_w = dict(
                n_candidates=int(wavelet_mask.sum()),
                eps=float(wavelet_reject_eps),
                min_samples=int(wavelet_reject_min_samples),
                ee_ratio_threshold=float(wavelet_reject_ee_ratio),
                n_segments=int(n_seg_w), n_noise_px=int(np.sum(lab_w == -1)),
                n_measured=int(ok_w.sum()),
                n_rejected=int(len(drop_ids)), dropped_px=0,
                rejected_ee_ratio=[round(float(ee_w[i - 1]), 3)
                                   for i in drop_ids])
            if len(drop_ids):
                # 亮星盘豁免：与亮星盘并集重叠 ≥ 阈值的 segment 整段不剔除、
                # 也不登记 spared_mask（它们属于亮星系统，refine 应正常掩膜）
                exempt_ids, rej_ids = [], []
                if ext_reject_bright_overlap > 0 and bright_disks:
                    # 逐 segment 计算重叠：只物化一个全图临时 mask，
                    # 避免 n_segments 个全图 bool mask 一次性物化导致 OOM
                    # （N81 2685² 单 mask 7.2 MB × n_rejected≈5250 ≈ 38 GB）
                    union = _disk_union_mask(bright_disks, seg_img_w.shape)
                    fr = np.zeros(len(drop_ids))
                    for k, i in enumerate(drop_ids):
                        m = seg_img_w == i
                        n = int(m.sum())
                        fr[k] = float((m & union).sum()) / n if n else 0.0
                    for k, i in enumerate(drop_ids):
                        (exempt_ids if fr[k] >= ext_reject_bright_overlap
                         else rej_ids).append(int(i))
                    info_w["n_exempted"] = len(exempt_ids)
                    info_w["exempted_overlap"] = [
                        round(float(f), 3)
                        for f, i in zip(fr, drop_ids)
                        if int(i) in exempt_ids]
                else:
                    rej_ids = [int(i) for i in drop_ids]
                drop_m = (np.isin(seg_img_w, rej_ids)
                          if rej_ids else np.zeros_like(seg_img_w, dtype=bool))
                info_w["dropped_px"] = int(drop_m.sum())
                wavelet_mask = wavelet_mask & ~drop_m
                spared_mask = drop_m.copy()   # 保护：refine 不得在其上重新加掩膜
                logger.info(
                    "展源剔除(wavelet)：DBSCAN %d segment，%d 个 ee_ratio<%.2f "
                    "→ 去除 %d px%s",
                    n_seg_w, len(drop_ids), wavelet_reject_ee_ratio,
                    info_w["dropped_px"],
                    f"，亮星盘豁免 {len(exempt_ids)} segment"
                    if exempt_ids else "")
            _ext_info = dict(_ext_info or {}, wavelet=info_w)
    else:
        wavelet_mask = np.zeros(work_data.shape, dtype=bool)
        n_labels_w = 0
    # ── Step 7b: negative ring detection via binary_fill_holes ──
    # Rings = negative w1 surrounding positive core. fill_holes finds enclosed
    # holes; keep only holes that contain positive pixels (genuine core).
    ring_mask = np.zeros(work_data.shape, dtype=bool)
    n_holes_total = 0
    if ring_min_area > 0:
        neg = w1 < -1.0 * sigma_local_w1
        if neg.any():
            filled = ndimage.binary_fill_holes(neg)
            holes = filled & ~neg
            if holes.any():
                hole_labeled, n_holes_total = ndimage.label(holes)
                hole_ids = np.arange(1, n_holes_total + 1)
                hole_areas = ndimage.sum(
                    np.ones_like(holes, dtype=np.int32), hole_labeled, hole_ids,
                )
                # Require hole to enclose positive w1 pixels (a genuine core)
                pos = w1 > 0
                pos_in_hole = ndimage.sum(
                    pos.astype(np.int32), hole_labeled, hole_ids,
                )
                holes_with_core = hole_ids[
                    (hole_areas >= ring_min_area) & (hole_areas <= ring_max_area)
                    & (pos_in_hole > 0)
                ]
                if len(holes_with_core) > 0:
                    hole_mask = np.isin(hole_labeled, holes_with_core)
                    # Dilate hole → intersect with neg → ring mask
                    dilated = ndimage.binary_dilation(
                        hole_mask, structure=np.ones((3, 3), dtype=bool), iterations=1,
                    )
                    ring_mask = dilated & neg
    logger.info(
        "Negative ring: %d holes with core in [%d,%d], %d ring px",
        n_holes_total, ring_min_area, ring_max_area, ring_mask.sum(),
    )

    point_source_mask = wavelet_mask | bright_mask | ring_mask
    _, n_sources = ndimage.label(point_source_mask)
    logger.info("Detected %d point sources (%d wavelet + bright + %d ring, area<=%d)",
                n_sources, n_labels_w, int(ring_mask.any()), max_area)

    # ── Step 8: wavelet iterative soft-thresholding inpainting ──
    # Start from pre-cleaned work_data (biharmonic-filled) to avoid point source
    # leakage into wavelet scales during inpainting reconstruction.
    filled_work = work_data.copy()
    if n_inpaint_iters > 0 and point_source_mask.any():
        for it in range(n_inpaint_iters):
            coeffs_inp = transform(filled_work, level=n_scales)
            # Proportional lambda: remove fixed fraction of |w1|/|w2| per iteration
            lam1 = inpaint_lambda_w1 * np.abs(coeffs_inp.data[0])
            lam2 = inpaint_lambda_w2 * np.abs(coeffs_inp.data[1])
            coeffs_inp.data[0] = _soft_threshold(coeffs_inp.data[0], lam1)
            coeffs_inp.data[1] = _soft_threshold(coeffs_inp.data[1], lam2)
            reconstructed = coeffs_inp.data.sum(axis=0)
            filled_work[point_source_mask] = reconstructed[point_source_mask]
        logger.info("Wavelet inpainting: %d iterations complete", n_inpaint_iters)
    elif point_source_mask.any():
        filled_work[point_source_mask] = np.nan
        bg = ndimage.median_filter(
            np.nan_to_num(filled_work, nan=np.nanmedian(filled_work)), size=9,
        )
        filled_work[np.isnan(filled_work)] = bg[np.isnan(filled_work)]

    # ── Step 8b: refine — re-run DAOStarFinder on cleaned, catch residuals ──
    def _reinflate(mask_full, base=None):
        """对给定掩膜重建 filled_work（re-inpaint）。

        base=None 时从 pre-cleaned work_data 出发（旧行为）；PLAN-3 缩径/
        去掩膜场景传 base=original_work——等价于"按新掩膜从头做 inpainting"，
        未掩膜像素保持原始星晕，掩膜区从周边真实通量重建（无旧重建补丁）。
        n_inpaint_iters>0 走小波软阈值迭代，否则中值滤波回填。
        """
        fw = (base if base is not None else work_data).copy()
        if n_inpaint_iters > 0:
            for it in range(n_inpaint_iters):
                coeffs_inp = transform(fw, level=n_scales)
                # Proportional lambda: remove fixed fraction of |w1|/|w2| per iteration
                lam1 = inpaint_lambda_w1 * np.abs(coeffs_inp.data[0])
                lam2 = inpaint_lambda_w2 * np.abs(coeffs_inp.data[1])
                coeffs_inp.data[0] = _soft_threshold(coeffs_inp.data[0], lam1)
                coeffs_inp.data[1] = _soft_threshold(coeffs_inp.data[1], lam2)
                reconstructed = coeffs_inp.data.sum(axis=0)
                fw[mask_full] = reconstructed[mask_full]
        else:
            fw[mask_full] = np.nan
            bg_f = ndimage.median_filter(
                np.nan_to_num(fw, nan=np.nanmedian(fw)), size=9)
            fw[np.isnan(fw)] = bg_f[np.isnan(fw)]
        return fw

    refine_disks_union = np.zeros(work_data.shape, dtype=bool)
    for refine_iter in range(n_refine_iters):
        # Run DAOStarFinder on current cleaned image (revert offset for detection)
        clean_detect = filled_work - offset if shifted else filled_work.copy()
        _, med_clean, rms_clean = sigma_clipped_stats(clean_detect, sigma=3.0, maxiters=5)
        # Relaxed roundness: inpainting makes residuals less circular
        refine_finder = DAOStarFinder(
            fwhm=3.0,
            threshold=refine_detection_threshold * rms_clean,
            roundlo=-0.9, roundhi=0.9,
            sharplo=0.0, sharphi=1.0,
        )
        refine_stars = refine_finder(clean_detect - med_clean)
        refine_mask = np.zeros(work_data.shape, dtype=bool)
        if refine_stars is not None and len(refine_stars) > 0:
            xs = np.round(refine_stars['xcentroid']).astype(int)
            ys = np.round(refine_stars['ycentroid']).astype(int)
            # All refine sources get the same fixed radius
            radii = np.full(len(xs), refine_radius, dtype=float)
            # ── 星表仲裁：refine 源与 II/293 星表 WCS 匹配 <2 px → 真点源。
            # 按星表星等分档半径，且不受 spared_mask 保护约束（保护只挡
            # 星表外的亮结/残峰）。波折根因：wavelet 7b 对暗弱点源有 ee_ratio
            # 假阳性（误判展源 + spared 刺孔），星表是点源真值的独立仲裁。──
            catalog_ok = np.zeros(len(xs), dtype=bool)
            _n_cat = 0
            if header is not None:
                try:
                    from astropy.wcs import WCS as _WCS
                    from astropy.table import Table as _Table
                    _catdir = catalog_dir or (
                        str(Path(output_dir) / "catalogs") if output_dir else None)
                    _catp = (Path(_catdir) / f"{debug_prefix}_II293.ecsv"
                             if (_catdir and debug_prefix) else None)
                    if _catp and Path(_catp).exists():
                        _tbl = _Table.read(_catp)
                        _wcs = _WCS(header)
                        _cx, _cy = _wcs.wcs_world2pix(
                            np.asarray(_tbl['RAJ2000'], float),
                            np.asarray(_tbl['DEJ2000'], float), 0)
                        _mg = np.asarray(_tbl['8.0mag'], float)
                        for _j in range(len(xs)):
                            _d2 = (_cx - xs[_j]) ** 2 + (_cy - ys[_j]) ** 2
                            _k = int(np.nanargmin(_d2))
                            if _d2[_k] <= 4.0 and np.isfinite(_mg[_k]):
                                catalog_ok[_j] = True
                                radii[_j] = (peak_radius_high if _mg[_k] < mag_low else
                                             peak_radius_mid if _mg[_k] < mag_high else
                                             peak_radius_low)
                                # radius_overrides 同样作用于仲裁分档（N115 PLAN-3）
                                if radius_overrides:
                                    for _ox, _oy, _orr in radius_overrides:
                                        if ((float(xs[_j]) - float(_ox)) ** 2
                                                + (float(ys[_j]) - float(_oy)) ** 2 <= 4.0):
                                            radii[_j] = int(_orr)
                                            print(f"[TRACE] refine 仲裁 override: ({xs[_j]:.0f},{ys[_j]:.0f}) m_cat={_mg[_k]:.2f} → r={int(_orr)}")
                                            break
                        _n_cat = int(catalog_ok.sum())
                        if _n_cat:
                            logger.info("refine 星表仲裁：%d/%d 个新增源匹配 II/293 → "
                                        "按星等分档，不受 spared 保护",
                                        _n_cat, len(xs))
                    else:
                        logger.warning("refine 星表仲裁：无星表缓存 %s → 跳过", _catp)
                except Exception as _exc:
                    logger.warning("refine 星表仲裁失败（%s）→ 跳过", _exc)
            # ── 展源剔除（refine 侧）：在**未清理**的 original_work 上测形态 ──
            # 星表认证源跳过形态剔除（真点源仲裁优先）。
            if extended_reject:
                is_ext_r, _ext_r = _reject_extended_sources(
                    original_work, np.asarray(refine_stars['xcentroid'], float),
                    np.asarray(refine_stars['ycentroid'], float),
                    g_fwhm_max=extended_reject_gfwhm,
                    ee_ratio_max=extended_reject_ee_ratio,
                    r_ee50_min=extended_reject_r_ee50)
                _ext_info = dict(_ext_info or {}, refine=_ext_r)
                is_ext_r = is_ext_r & ~catalog_ok  # 星表认证源：真点源，仲裁优先
                _ext_r["n_catalog"] = _n_cat
                if is_ext_r.any():
                    # 亮星盘豁免：落在 Step 3 亮星盘并集内 ≥ 阈值者不降级
                    # （正是这类源此前造成亮源掩膜中心空洞）
                    idx_r = np.where(is_ext_r)[0]
                    exempt_r = np.zeros(len(idx_r), dtype=bool)
                    if ext_reject_bright_overlap > 0 and bright_disks:
                        yy8, xx8 = np.mgrid[:work_data.shape[0],
                                            :work_data.shape[1]]
                        own = [(xx8 - a) ** 2 + (yy8 - b) ** 2 <= refine_radius ** 2
                               for a, b in zip(
                                   np.asarray(refine_stars['xcentroid'], float)[is_ext_r],
                                   np.asarray(refine_stars['ycentroid'], float)[is_ext_r])]
                        fr = _disk_overlap_fractions(own, bright_disks)
                        exempt_r = fr >= ext_reject_bright_overlap
                        _ext_r["n_exempted"] = int(exempt_r.sum())
                    exempt = np.zeros(len(xs), dtype=bool)
                    exempt[idx_r] = exempt_r
                    radii[is_ext_r & ~exempt] = extended_reject_radius
                    logger.info(
                        "展源剔除(refine)：%d/%d 个新增源判为展源 → 半径降为 %.0f px%s",
                        int(is_ext_r.sum()), len(xs), extended_reject_radius,
                        f"，亮星盘豁免 {int(exempt_r.sum())} 个" if exempt_r.any() else "")
            radii = np.clip(
                radii, bright_mask_radius_min, bright_mask_radius_max,
            ).astype(int)

            for xc, yc, r in zip(xs, ys, radii):
                if 0 <= yc < refine_mask.shape[0] and 0 <= xc < refine_mask.shape[1]:
                    rr = np.sqrt((xx - xc)**2 + (yy - yc)**2)
                    refine_mask |= rr <= r
        refine_disks_union |= refine_mask
        # 保护像素：wavelet 侧判定为延展而刻意保留的结构，
        # 不得被 refine 重新当作 «残留源» 掩掉（否则剔除被部分抵消）。
        prot = spared_mask if spared_mask is not None else np.zeros_like(refine_mask, dtype=bool)
        # 星表认证源的完整盘不受 spared 保护约束（真点源仲裁）
        catalog_mask = np.zeros_like(refine_mask, dtype=bool)
        if refine_stars is not None and len(refine_stars) and catalog_ok.any():
            yy_c, xx_c = np.mgrid[:refine_mask.shape[0], :refine_mask.shape[1]]
            for _j in np.where(catalog_ok)[0]:
                catalog_mask |= (xx_c - xs[_j]) ** 2 + (yy_c - ys[_j]) ** 2 <= radii[_j] ** 2
        new_mask = ((refine_mask & ~point_source_mask & ~prot)
                    | (catalog_mask & ~point_source_mask))
        if new_mask.any():
            point_source_mask |= new_mask
            # Re-inpaint: start from pre-cleaned work_data
            filled_work = _reinflate(point_source_mask)
            logger.info("Refine %d/%d: %d new sources, %d px, re-inpainted",
                        refine_iter + 1, n_refine_iters,
                        len(refine_stars) if refine_stars is not None else 0,
                        new_mask.sum())
        else:
            logger.info("Refine %d/%d: no new sources found", refine_iter + 1, n_refine_iters)

    # ── 环状连通域填补：spared_mask 刺穿的 refine 盘填实 + 补一轮 inpaint ──
    point_source_mask, n_ring_filled, ring_fill_px = _fill_rings(
        point_source_mask, refine_disks_union, ring_hole_min)
    if n_ring_filled:
        filled_work = _reinflate(point_source_mask)
        logger.info("环状连通域填补: %d 个洞填实 (%d px)，已补 inpaint",
                    n_ring_filled, ring_fill_px)

    # ── 星表扫描：II/293 点源真值直接盖章（不依赖检出器灵敏度）──
    # 背景：DAO 两遍检测的实用灵敏度约到 9 mag，更暗的星表星（9.4-10.6 mag，
    # 峰值仅 4-8σ）整类漏网残留。星表即点源真值，直接按星等分档盖章。
    n_sweep = 0
    sweep_px = 0
    if catalog_sweep_mag_max > 0 and header is not None:
        try:
            from astropy.wcs import WCS as _WCS
            from astropy.table import Table as _Table
            _catdir = catalog_dir or (
                str(Path(output_dir) / "catalogs") if output_dir else None)
            _catp = (Path(_catdir) / f"{debug_prefix}_II293.ecsv"
                     if (_catdir and debug_prefix) else None)
            if _catp and Path(_catp).exists():
                _tbl = _Table.read(_catp)
                _wcs = _WCS(header)
                _cx, _cy = _wcs.wcs_world2pix(
                    np.asarray(_tbl['RAJ2000'], float),
                    np.asarray(_tbl['DEJ2000'], float), 0)
                _mg = np.asarray(_tbl['8.0mag'], float)
                _h, _w2 = point_source_mask.shape
                _yy, _xx = np.mgrid[:_h, :_w2]
                _sweep_mask = np.zeros_like(point_source_mask, dtype=bool)
                for _j in range(len(_tbl)):
                    if not np.isfinite(_mg[_j]) or _mg[_j] > catalog_sweep_mag_max:
                        continue
                    _xc, _yc = _cx[_j], _cy[_j]
                    if not (0 <= _yc < _h and 0 <= _xc < _w2):
                        continue
                    _r = (peak_radius_high if _mg[_j] < mag_low else
                          peak_radius_mid if _mg[_j] < mag_high else peak_radius_low)
                    # 暗档：mag ≥ faint_mag 的暗星用更小半径（默认 3 px）
                    if (catalog_sweep_faint_mag > 0 and catalog_sweep_faint_radius > 0
                            and _mg[_j] >= catalog_sweep_faint_mag):
                        _r = catalog_sweep_faint_radius
                    # radius_overrides 同样作用于扫描盖章（与 Step3 一致，N115 PLAN-3）
                    if radius_overrides:
                        for _ox, _oy, _orr in radius_overrides:
                            if ((_xc - float(_ox)) ** 2 + (_yc - float(_oy)) ** 2
                                    <= 4.0):
                                _r = int(_orr)
                                print(f"[TRACE] sweep override: ({_xc:.0f},{_yc:.0f}) → r={_r}")
                                break
                    _sweep_mask |= (_xx - _xc) ** 2 + (_yy - _yc) ** 2 <= _r ** 2
                    n_sweep += 1
                _sweep_new = _sweep_mask & ~point_source_mask
                sweep_px = int(_sweep_new.sum())
                if _sweep_new.any():
                    point_source_mask |= _sweep_mask
                    filled_work = _reinflate(point_source_mask)
                    logger.info("星表扫描：%d 个 II/293 源 (8.0mag<=%.1f) 盖章，"
                                "新增 %d px，已补 inpaint", n_sweep,
                                catalog_sweep_mag_max, sweep_px)
            else:
                logger.warning("星表扫描：无星表缓存 %s → 跳过", _catp)
        except Exception as _exc:
            logger.warning("星表扫描失败（%s）→ 跳过", _exc)

    # ── 人工掩膜覆盖（PLAN-3 逐样本；config 缺省 None → 零影响）──
    n_manual_disks = 0
    n_manual_grow = 0
    manual_px = 0
    manual_region = np.zeros(point_source_mask.shape, dtype=bool)  # 人工增量区域（扩散填充用）
    if manual_grow:
        lab_m, _nm = ndimage.label(point_source_mask)
        _grow_mask = np.zeros_like(point_source_mask, dtype=bool)
        for _gx, _gy, _dr in manual_grow:
            _gx, _gy, _dr = int(_gx), int(_gy), int(_dr)
            _lid = lab_m[_gy, _gx]
            if _lid == 0:
                # 不在掩膜上 → 找 15 px 内最近连通域
                _ys, _xs = np.where(point_source_mask[
                    max(0, _gy-15):_gy+16, max(0, _gx-15):_gx+16])
                if len(_ys) == 0:
                    logger.warning("manual_grow: (%d,%d) 15px 内无掩膜 → 跳过", _gx, _gy)
                    continue
                _d2 = (_ys + max(0, _gy-15) - _gy)**2 + (_xs + max(0, _gx-15) - _gx)**2
                _k = int(np.argmin(_d2))
                _lid = lab_m[_ys[_k] + max(0, _gy-15), _xs[_k] + max(0, _gx-15)]
            _comp = lab_m == _lid
            _grown = ndimage.binary_dilation(_comp, iterations=_dr)
            _grow_mask |= _grown & ~point_source_mask
            n_manual_grow += 1
            logger.info("manual_grow: (%d,%d) 连通域膨胀 %d px", _gx, _gy, _dr)
        if _grow_mask.any():
            manual_px += int(_grow_mask.sum())
            point_source_mask |= _grow_mask
            manual_region |= _grown  # 完整膨胀域（含与既有掩膜重叠处，扩散需覆盖鼓包）
    if manual_disks:
        _h_m, _w_m = point_source_mask.shape
        _yy_m, _xx_m = np.mgrid[:_h_m, :_w_m]
        _disk_mask = np.zeros_like(point_source_mask, dtype=bool)
        for _dx, _dy, _dr in manual_disks:
            _dx, _dy, _dr = int(_dx), int(_dy), int(_dr)
            _disk_mask |= (_xx_m - _dx) ** 2 + (_yy_m - _dy) ** 2 <= _dr ** 2
            n_manual_disks += 1
            logger.info("manual_disk: (%d,%d) r=%d", _dx, _dy, _dr)
        _disk_new = _disk_mask & ~point_source_mask
        if _disk_new.any():
            manual_px += int(_disk_new.sum())
            point_source_mask |= _disk_mask
        manual_region |= _disk_mask  # 完整盘域：鼓包常落在与 sweep 盘重叠处
    if n_manual_disks or n_manual_grow:
        filled_work = _reinflate(point_source_mask)
        if manual_inpaint_mode == "diffuse" and manual_region.any():
            # wavelet 重建只阈值化 w1/w2，粗尺度源通量会在掩膜区留鼓包；
            # 人工增量区域再用 Laplace 扩散收敛到边界（PLAN-3 N81 标定）
            filled_work = _diffuse_fill(filled_work, manual_region, iters=800)
            logger.info("人工掩膜扩散填充：%d px 区域 Laplace 收敛", int(manual_region.sum()))
        logger.info("人工掩膜覆盖：%d 盘 + %d 扩径，新增 %d px，已补 inpaint",
                    n_manual_disks, n_manual_grow, manual_px)

    # ── 人工去掩膜（PLAN-3）：矩形内最大 2 个连通域整体移除 + 补 inpaint ──
    if manual_unmask_rect:
        lab_u, _ = ndimage.label(point_source_mask)
        removed_px = 0
        _unmask = np.zeros_like(point_source_mask, dtype=bool)
        for _r in manual_unmask_rect:
            _x0, _x1, _y0, _y1 = (int(v) for v in _r[:4])
            _in = np.zeros_like(point_source_mask, dtype=bool)
            _in[_y0:_y1 + 1, _x0:_x1 + 1] = True
            _hit = point_source_mask & _in
            _labs, _cnt = np.unique(lab_u[_hit], return_counts=True)
            if len(_labs) == 0:
                logger.warning("manual_unmask_rect: %s 矩形内无掩膜 → 跳过", _r)
                continue
            # 条目第 5 元素可选：'all'/负数 = 移除全部相交连通域；
            # 缺省 = 2（历史行为：仅最大 2 个）
            _top = _r[4] if len(_r) > 4 else 2
            if isinstance(_top, str) and _top.lower() == 'all':
                _order = np.argsort(_cnt)[::-1]
            elif int(_top) < 0:
                _order = np.argsort(_cnt)[::-1]
            else:
                _order = np.argsort(_cnt)[::-1][:int(_top)]
            for _k in _order:
                _unmask |= lab_u == _labs[_k]
            logger.info("manual_unmask_rect: %s 移除 %d 个连通域（%s），共 %d px",
                        _r, len(_order),
                        [(int(_labs[_k]), int(_cnt[_k])) for _k in _order],
                        int(sum(_cnt[_k] for _k in _order)))
        _unmask &= point_source_mask
        removed_px = int(_unmask.sum())
        if removed_px:
            point_source_mask &= ~_unmask
            # 恢复被移除像素的原始通量（work_data 环带处可能已被 Step4 改写）
            filled_work[_unmask] = original_work[_unmask]
            # 按新掩膜重做 inpainting（只更新保留掩膜像素）
            filled_work = _reinflate(point_source_mask)
            logger.info("人工去掩膜：移除 %d px，原始通量已恢复，核心已重做 inpaint",
                        removed_px)



    # ── 人工缩径（PLAN-3）：去掉环带掩膜 + 补 inpaint ──
    if manual_shrink_disk:
        _h_s, _w_s = point_source_mask.shape
        _yy_s, _xx_s = np.mgrid[:_h_s, :_w_s]
        _shrink = np.zeros_like(point_source_mask, dtype=bool)
        for _sx, _sy, _rk, _rc in manual_shrink_disk:
            _rr = (_xx_s - _sx) ** 2 + (_yy_s - _sy) ** 2
            _mask_in = (_rr > _rk ** 2) & (_rr <= _rc ** 2) & point_source_mask
            _shrink |= _mask_in
            logger.info("manual_shrink_disk: (%d,%d) 去除 %d–%d px 环带掩膜 %d px",
                        _sx, _sy, _rk, _rc, int(_mask_in.sum()))
        _shrink &= point_source_mask
        if _shrink.any():
            point_source_mask &= ~_shrink
            # PLAN-3：以 original_work（星晕完好）为底，清除环带用
            # Laplace 扩散填充（从周边真实星晕边界收敛，无锐利边缘）
            # + 环带噪声匹配（避免过度平滑圆盘观感）
            # 1) 掩膜更新在先：环带移出掩膜
            # 2) 恢复环带原始星晕——filled_work 环带处是此前的重建值（45px 盘
            #    的平滑填充），必须从 original_work（Step4 biharmonic 前副本）
            #    恢复原始通量；不能用 work_data（同样被 Step4 改写，N115 实测）
            filled_work[_shrink] = original_work[_shrink]
            # 3) 按新掩膜（r_keep 核心）重做 inpainting：只更新保留掩膜像素，
            #    环带原始星晕不动
            filled_work = _reinflate(point_source_mask)
            # 4) 可选扩散平滑（manual_inpaint_mode='diffuse'）
            if manual_inpaint_mode == "diffuse":
                rng_seed = 20261020
                for _k_i, (_sx, _sy, _rk, _rc) in enumerate(manual_shrink_disk):
                    _reg = np.zeros_like(point_source_mask, dtype=bool)
                    _yy_r, _xx_r = np.mgrid[:_reg.shape[0], :_reg.shape[1]]
                    _reg[(_xx_r - _sx) ** 2 + (_yy_r - _sy) ** 2 <= _rk ** 2] = True
                    sd = _diffuse_fill_region(filled_work, _reg,
                                              seed=rng_seed + _k_i, noise=False)
                    logger.info("扩散填充: (%d,%d) 核心r<=%d 区域 %d px (σ=%.2f)",
                                _sx, _sy, _rk, int(_reg.sum()), sd)
            logger.info("人工缩径：移除 %d px，环带原始星晕已恢复，核心已重做 inpaint",
                        int(_shrink.sum()))

    # ── 残斑终处置：噪声合成填充（极亮星 inpaint 无法归零，PLAN-3 N81）──
    n_noise = 0
    if noise_fill:
        filled_work, n_noise = _noise_fill_disk(
            filled_work, point_source_mask,
            int(noise_fill.get("x", 0)), int(noise_fill.get("y", 0)),
            r=int(noise_fill.get("r", 45)),
            r_in=int(noise_fill.get("ann_in", 8)),
            r_out=int(noise_fill.get("ann_width", 25)),
            seed=int(noise_fill.get("seed", 20261020)))

    # ── 衍射尖峰掩膜（PLAN-3 逐样本开关）──
    # ⚠ 2026-10-20 N81 实测失败弃用：p99 角向检测出的 23 条"条纹"多为星场巧合
    #   放射结构，楔形 inpaint 后条纹仍可见、且误掩 genuine 星场特征。
    #   保留代码供追溯，调用已注释；spike_mask 配置键不再生效。
    n_spikes = 0
    spike_px = 0
    if False and spike_mask:
        point_source_mask, n_spikes, spike_px, _angles = _mask_diffraction_spikes(
            point_source_mask, original_work,
            int(spike_mask.get("x", 0)), int(spike_mask.get("y", 0)),
            r_in=int(spike_mask.get("r_in", 45)),
            r_out=int(spike_mask.get("r_out", 250)),
            snr=float(spike_mask.get("snr", 5.0)))
        if n_spikes:
            filled_work = _reinflate(point_source_mask)
            logger.info("尖峰掩膜后已补 inpaint（%d px）", spike_px)

    # ── 人工小连通域清除（PLAN-3）：全图移除 <N px 的掩膜连通域 ──
    if remove_small_components and remove_small_components > 0:
        _lab_s, _n_s = ndimage.label(point_source_mask)
        _sz_s = np.bincount(_lab_s.ravel())
        _small = np.zeros_like(point_source_mask, dtype=bool)
        _n_rm = 0
        for _i in range(1, _n_s + 1):
            if _sz_s[_i] < remove_small_components:
                _small |= _lab_s == _i
                _n_rm += 1
        _small &= point_source_mask
        _px_s = int(_small.sum())
        if _px_s:
            point_source_mask &= ~_small
            logger.info("remove_small_components: 清除 < %d px 连通域 %d 个（%d px）",
                        remove_small_components, _n_rm, _px_s)
        else:
            logger.info("remove_small_components: 无 < %d px 连通域", remove_small_components)

    # Re-count sources after refine
    _, n_sources = ndimage.label(point_source_mask)

    # ── Step 9: sigma_map via sparse-grid NaN-aware MAD ──
    # Compute sliding MAD on sparse grid (stride px), then interpolate to
    # full resolution. Dramatically faster than per-pixel generic_filter and
    # naturally avoids NaN valleys from large masks.
    w1_masked = w1_orig.copy()
    w1_masked[point_source_mask] = np.nan
    hw = mad_window // 2

    # Sparse grid
    grid_ys = np.arange(hw, w1_orig.shape[0] - hw, sigma_stride)
    grid_xs = np.arange(hw, w1_orig.shape[1] - hw, sigma_stride)
    sigma_grid = np.full((len(grid_ys), len(grid_xs)), np.nan)
    min_valid = int(mad_window**2 * 0.3)  # require ≥30% valid pixels

    for i, gy in enumerate(grid_ys):
        y1, y2 = gy - hw, gy + hw + 1
        for j, gx in enumerate(grid_xs):
            x1, x2 = gx - hw, gx + hw + 1
            win = w1_masked[y1:y2, x1:x2]
            n_valid = np.sum(~np.isnan(win))
            if n_valid < min_valid:
                continue
            # MAD from the full nan-aware window
            med = float(np.nanmedian(win))
            sigma_grid[i, j] = 1.4826 * float(np.nanmedian(np.abs(win - med)))

    # Interpolate to full resolution (linear, nearest for edge pixels)
    from scipy.interpolate import griddata
    gyv, gxv = np.meshgrid(grid_ys, grid_xs, indexing='ij')
    valid = ~np.isnan(sigma_grid)
    if valid.sum() < 4:
        # Fallback: global sigma
        sigma_map = np.full(w1_orig.shape, float(np.nanmedian(np.abs(w1_orig[~point_source_mask])) * 1.4826))
    else:
        points = np.column_stack([gyv[valid], gxv[valid]])
        values = sigma_grid[valid]
        yy_full, xx_full = np.mgrid[:w1_orig.shape[0], :w1_orig.shape[1]]
        sigma_map = griddata(points, values, (yy_full, xx_full), method='linear')
        # Fill any remaining NaN (edges) with nearest-neighbor interpolation
        if np.isnan(sigma_map).any():
            sigma_map_nn = griddata(points, values, (yy_full, xx_full), method='nearest')
            sigma_map = np.where(np.isnan(sigma_map), sigma_map_nn, sigma_map)
    logger.info("  sigma_map: stride=%d, %d grid points, %d valid → interpolated",
                sigma_stride, sigma_grid.size, valid.sum())

    # ── Step 9c: σ_map 噪声传播缩放（与 cleaned 平滑保持一致）──
    # cleaned 经 FWHM=cleaned_smooth_fwhm 高斯平滑后，白噪声标准差按
    # √(Σk²) = 1/(2√π·σ_g) 缩小（σ_g = FWHM/2.3548）。σ_map 表征
    # bootstrap 扰动与误差加权，必须与平滑后的数据噪声一致。
    if cleaned_smooth_fwhm and cleaned_smooth_fwhm > 0:
        _sig_g = cleaned_smooth_fwhm / 2.3548200450309493
        _noise_factor = 1.0 / (2.0 * np.sqrt(np.pi) * _sig_g)
        sigma_map *= _noise_factor
        logger.info("  sigma_map 噪声传播缩放: FWHM=%.1f px → ×%.3f",
                    cleaned_smooth_fwhm, _noise_factor)

    # # ── Step 9b: bg_map — fast sliding median on original image ──
    # # Fill point_source_mask with global median → C-optimised
    # # ndimage.median_filter avoids the 135s generic_filter overhead.
    # data_for_bg = original_work.copy()
    # bg_global = float(np.median(data_for_bg[~point_source_mask]))
    # data_for_bg[point_source_mask] = bg_global
    # bg_map_raw = ndimage.median_filter(data_for_bg, size=mad_window)
    # # Revert offset to original flux units
    # bg_map = bg_map_raw - offset if shifted else bg_map_raw

    # ── Step 10: revert offset ──
    cleaned_data = filled_work
    if cleaned_smooth_fwhm and cleaned_smooth_fwhm > 0:
        from scipy.ndimage import gaussian_filter as _gauss
        _sigma = cleaned_smooth_fwhm / 2.3548
        cleaned_data = _gauss(cleaned_data, sigma=_sigma, mode="nearest")
        logger.info("cleaned 平滑: FWHM=%.1f px (σ=%.2f), mode=nearest",
                    cleaned_smooth_fwhm, _sigma)
    if shifted:
        cleaned_data = filled_work - offset

    return {
        "cleaned_data": cleaned_data,
        "sigma_map": sigma_map,
        # "bg_map": bg_map,
        "point_source_mask": point_source_mask,
        "bright_mask": bright_mask,
        "w1_precleaned": w1,
        "n_sources": n_sources,
        # For scales diagnostic
        "work_data": original_work,
        "precleaned_work": filled_work,
        "scales": coeffs.data,  # w1..wN, cN
        "photocal": _photocal_info,
        "extended_reject": _ext_info,
        "ring_fill": {"n_filled": int(n_ring_filled), "filled_px": int(ring_fill_px)},
        "catalog_sweep": {"n_sources": int(n_sweep), "added_px": int(sweep_px)},
        "spike_mask": {"n_spikes": int(n_spikes), "added_px": int(spike_px)},
        "noise_fill": {"n_filled": int(n_noise)},
        "manual_unmask": {"applied": bool(manual_unmask_rect)},
        "manual_adjust": {"n_disks": int(n_manual_disks), "n_grow": int(n_manual_grow),
                          "added_px": int(manual_px)},
    }


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


def _load_preprocess_config(
    config_path: str | Path | None = None,
) -> dict:
    """Load preprocessing parameters from a YAML config file.

    Priority: explicit config_path > test_config_real.yaml in base dir > built-in defaults.

    Parameters
    ----------
    config_path : str, Path, or None
        Explicit path to config file. If None, looks for test_config_real.yaml.

    Returns
    -------
    dict with keys matching preprocess_glimpse_image() kwargs.
    """
    import yaml

    base_dir = Path(__file__).parent

    # Resolve config path
    if config_path is not None:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = base_dir / cfg_file
    else:
        cfg_file = base_dir / "test_config_real.yaml"

    if not cfg_file.exists():
        logger.debug("Config file not found: %s — using built-in defaults", cfg_file)
        return {}

    with open(cfg_file) as f:
        raw = yaml.safe_load(f) or {}

    preprocess_cfg = raw.get("preprocess", {})
    if not preprocess_cfg:
        return {}

    # Map config keys to function kwargs
    params = {}
    key_map = {
        "sigma_threshold": "sigma_threshold",
        "max_area": "max_area",
        "mad_window": "mad_window",
        "sigma_stride": "sigma_stride",
        "n_scales": "n_scales",
        "detection_threshold": "detection_threshold",
        "max_ellipticity": "max_ellipticity",
        "bright_mask_radius_max": "bright_mask_radius_max",
        "bright_mask_radius_min": "bright_mask_radius_min",
        "peak_threshold_low": "peak_threshold_low",
        "peak_threshold_high": "peak_threshold_high",
        "peak_sigma_low": "peak_sigma_low",
        "peak_sigma_high": "peak_sigma_high",
        "photocal": "photocal",
        "mag_low": "mag_low",
        "mag_high": "mag_high",
        "catalog_dir": "catalog_dir",
        "catalog_min_matches": "catalog_min_matches",
        "photocal_ap_radius": "photocal_ap_radius",
        "photocal_ann_in": "photocal_ann_in",
        "photocal_ann_out": "photocal_ann_out",
        "extended_reject": "extended_reject",
        "ring_hole_min": "ring_hole_min",
        "catalog_sweep_mag_max": "catalog_sweep_mag_max",
        "catalog_sweep_faint_mag": "catalog_sweep_faint_mag",
        "catalog_sweep_faint_radius": "catalog_sweep_faint_radius",
        "manual_disks": "manual_disks",
        "manual_grow": "manual_grow",
        "spike_mask": "spike_mask",
        "manual_inpaint_mode": "manual_inpaint_mode",
        "noise_fill": "noise_fill",
        "manual_unmask_rect": "manual_unmask_rect",
        "manual_shrink_disk": "manual_shrink_disk",
        "radius_overrides": "radius_overrides",
        "remove_small_components": "remove_small_components",
        "cleaned_smooth_fwhm": "cleaned_smooth_fwhm",
        "extended_reject_gfwhm": "extended_reject_gfwhm",
        "extended_reject_ee_ratio": "extended_reject_ee_ratio",
        "extended_reject_r_ee50": "extended_reject_r_ee50",
        "extended_reject_radius": "extended_reject_radius",
        "ext_reject_bright_overlap": "ext_reject_bright_overlap",
        "wavelet_reject": "wavelet_reject",
        "wavelet_reject_eps": "wavelet_reject_eps",
        "wavelet_reject_min_samples": "wavelet_reject_min_samples",
        "wavelet_reject_ee_ratio": "wavelet_reject_ee_ratio",
        "peak_radius_low": "peak_radius_low",
        "peak_radius_mid": "peak_radius_mid",
        "peak_radius_high": "peak_radius_high",
        "refine_radius": "refine_radius",
        "bright_fill_method": "bright_fill_method",
        "bright_fill_expand": "bright_fill_expand",
        "bright_fill_outlier_sigma": "bright_fill_outlier_sigma",
        "ring_min_area": "ring_min_area",
        "ring_max_area": "ring_max_area",
        "n_inpaint_iters": "n_inpaint_iters",
        "inpaint_lambda_w1": "inpaint_lambda_w1",
        "n_refine_iters": "n_refine_iters",
        "refine_detection_threshold": "refine_detection_threshold",
        "inpaint_lambda_w2": "inpaint_lambda_w2",
        "debug_scales": "debug_scales",
    }
    for cfg_key, fn_key in key_map.items():
        if cfg_key in preprocess_cfg:
            params[fn_key] = preprocess_cfg[cfg_key]

    # output_dir comes from pipeline section
    pipeline_cfg = raw.get("pipeline", {})
    if "output_dir" in pipeline_cfg:
        params["output_dir"] = str(base_dir / pipeline_cfg["output_dir"])

    logger.info("Loaded preprocess config: %s", params)
    return params


# ---------------------------------------------------------------------------
# Programmatic entry point (for run_test_plan_real.py)
# ---------------------------------------------------------------------------


def preprocess_single_bubble(
    name: str,
    fits_science: Path,
    output_dir: Path,
    config: dict,
) -> dict:
    """预处理单个 bubble：加载科学图像 → 去点源 → 保存 cleaned/sigma FITS + 诊断图。

    Parameters
    ----------
    name : str
        Bubble 名称，如 "N131"。
    fits_science : Path
        科学图像 FITS 文件的绝对路径。
    output_dir : Path
        输出文件保存目录（cleaned/sigma FITS + diagnostic PNG 写入此处）。
    config : dict
        preprocess 段的参数字典（key 为函数 kwarg 名，如 sigma_threshold 等）。

    Returns
    -------
    dict with keys:
        name : str
        cleaned_path : Path       — cleaned FITS
        sigma_path : Path         — sigma_map FITS
        diagnostic_path : Path    — 2×2 诊断 PNG
        n_sources : int
        n_bright_sources : int
        sigma_mean : float
        sigma_median : float
        elapsed_sec : float
    """
    from astropy.visualization import ZScaleInterval
    import time

    # ── 1. Load FITS ──
    logger.info("preprocess_single_bubble: %s → %s", name, fits_science)
    with fits.open(str(fits_science)) as hdul:
        data = hdul[0].data.astype(np.float64)
        if data.ndim == 3:
            data = data[0]
        original_header = hdul[0].header.copy()
    for _strip_key in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2",
                        "EXTEND", "BSCALE", "BZERO", "BLANK", "DATAMIN", "DATAMAX"):
        original_header.pop(_strip_key, None)
    logger.info("  image shape: %s, range: [%.2f, %.2f]", data.shape, data.min(), data.max())

    # ── 2. Run preprocessing ──
    if config.get("debug_scales"):
        config["output_dir"] = str(output_dir)  # ensure scales go to preprocess dir
    t0 = time.perf_counter()
    _cfg = dict(config)
    _cfg.setdefault("header", original_header)      # photocal 需要 WCS
    _cfg.setdefault("output_dir", str(output_dir))  # photocal 需要（定标图 / 星表缓存目录）
    result = preprocess_glimpse_image(data, **_cfg, debug_prefix=name)
    elapsed = time.perf_counter() - t0

    # ── 3. Save FITS ──
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = output_dir / f"{name}_8um_cleaned.fits"
    sigma_path = output_dir / f"{name}_8um_sigma.fits"

    fits.PrimaryHDU(
        data=result["cleaned_data"].astype(np.float32),
        header=original_header,
    ).writeto(str(cleaned_path), overwrite=True)
    fits.PrimaryHDU(
        data=result["sigma_map"].astype(np.float32),
        header=original_header,
    ).writeto(str(sigma_path), overwrite=True)

    logger.info("  saved: %s", cleaned_path.name)
    logger.info("  saved: %s", sigma_path.name)

    # ── 4. Generate 2×2 diagnostic plot ──
    diagnostic_path = output_dir / f"{name}_preprocess_diagnostic.png"
    zscale = ZScaleInterval()
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))

    # Panel 1: Original
    v1, v2 = zscale.get_limits(data)
    axes[0, 0].imshow(data, cmap="viridis", vmin=v1, vmax=v2, origin="lower")
    axes[0, 0].set_title(f"Original ({name}, GLIMPSE 8μm)")

    # Panel 2: Point source mask
    ps_mask = result.get("point_source_mask", np.zeros_like(data, dtype=bool))
    axes[0, 1].imshow(ps_mask.astype(float), cmap="Reds", origin="lower")
    axes[0, 1].set_title(f"Point Source Mask — {name}")

    # Panel 3: Cleaned
    cleaned = result["cleaned_data"]
    v1, v2 = zscale.get_limits(cleaned)
    axes[1, 0].imshow(cleaned, cmap="viridis", vmin=v1, vmax=v2, origin="lower")
    axes[1, 0].set_title(f"Cleaned ({name})")

    # Panel 4: sigma_map
    sigma_map = result["sigma_map"]
    v1, v2 = zscale.get_limits(sigma_map)
    im = axes[1, 1].imshow(sigma_map, cmap="viridis", vmin=v1, vmax=v2, origin="lower")
    axes[1, 1].set_title(f"σ_map ({name})")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(diagnostic_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("  saved diagnostic: %s", diagnostic_path.name)

    # ── 4b. Generate scales diagnostic + persist for --only-plot ──
    scales = result.get("scales")
    work_raw = result.get("work_data")
    precleaned_raw = result.get("precleaned_work")
    if scales is not None and len(scales) >= 6 and work_raw is not None:
        n_sc = len(scales) - 1  # w1..wN, cN
        scale_labels = [f"w{j+1}" for j in range(n_sc)] + [f"c{n_sc}"]
        panels = [work_raw, precleaned_raw] + [scales[j] for j in range(n_sc)] + [scales[-1]]
        panel_titles = ["work_data", "precleaned"] + scale_labels
        file_labels = ["work_data", "precleaned"] + scale_labels

        # Save scale FITS for --only-plot
        for label, arr in zip(file_labels, panels):
            fpath = output_dir / f"{name}_scale_{label}.fits"
            fits.PrimaryHDU(data=arr.astype(np.float32), header=original_header).writeto(
                str(fpath), overwrite=True)

        # Diagnostic plot
        scales_path = output_dir / f"{name}_scales_diagnostic.png"
        fig2, axs = plt.subplots(2, 4, figsize=(14, 7))
        for idx, (ax, arr, tl) in enumerate(zip(axs.flat, panels, panel_titles)):
            v1, v2 = zscale.get_limits(arr)
            ax.imshow(arr, cmap="viridis", vmin=v1, vmax=v2, origin="lower")
            ax.set_title(tl)
            ax.set_xticks([]); ax.set_yticks([])
        fig2.tight_layout()
        fig2.savefig(scales_path, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        logger.info("  saved scales diagnostic: %s", scales_path.name)

    # ── 5. Save intermediates for --only-plot mode ──
    w1_precleaned = result.get("w1_precleaned")
    if w1_precleaned is not None:
        w1_path = output_dir / f"{name}_w1_precleaned.fits"
        fits.PrimaryHDU(
            data=w1_precleaned.astype(np.float32),
            header=original_header,
        ).writeto(str(w1_path), overwrite=True)
        logger.info("  saved: %s", w1_path.name)
    else:
        w1_path = None

    ps_mask = result.get("point_source_mask")
    if ps_mask is not None:
        mask_path = output_dir / f"{name}_ps_mask.fits"
        fits.PrimaryHDU(
            data=ps_mask.astype(np.uint8),
            header=original_header,
        ).writeto(str(mask_path), overwrite=True)
        logger.info("  saved: %s", mask_path.name)
    else:
        mask_path = None

    # ── 6. Save result summary for --only-plot mode ──
    import json as _json
    rr = {
        "name": name,
        "n_sources": result["n_sources"],
        "photocal": result.get("photocal"),
        "extended_reject": result.get("extended_reject"),
        "ring_fill": result.get("ring_fill"),
        "catalog_sweep": result.get("catalog_sweep"),
        "noise_fill": result.get("noise_fill"),
        "manual_unmask": result.get("manual_unmask"),
        "spike_mask": result.get("spike_mask"),
        "manual_adjust": result.get("manual_adjust"),
        "sigma_mean": float(sigma_map.mean()),
        "sigma_median": float(np.median(sigma_map)),
        "elapsed_sec": elapsed,
        "cleaned_path": str(cleaned_path),
        "sigma_path": str(sigma_path),
        "w1_precleaned_path": str(w1_path) if w1_path else None,
        "ps_mask_path": str(mask_path) if mask_path else None,
        "diagnostic_path": str(diagnostic_path),
    }
    result_json_path = output_dir / f"{name}_result.json"
    result_json_path.write_text(_json.dumps(rr, indent=2, default=str), encoding="utf-8")
    logger.info("  saved: %s", result_json_path.name)

    return {
        "name": name,
        "cleaned_path": cleaned_path,
        "sigma_path": sigma_path,
        "diagnostic_path": diagnostic_path,
        "w1_precleaned_path": w1_path,
        "ps_mask_path": mask_path,
        "result_json_path": result_json_path,
        "n_sources": result["n_sources"],
        "n_bright_sources": result.get("n_bright_sources", 0),
        "sigma_mean": float(sigma_map.mean()),
        "sigma_median": float(np.median(sigma_map)),
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# CLI test entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    p = argparse.ArgumentParser(
        description="GLIMPSE 8μm point source removal + noise estimation"
    )
    p.add_argument(
        "--config",
        default=None,
        help="YAML config file (default: test_config_real.yaml)",
    )
    p.add_argument(
        "--name",
        default="N131",
        help="Bubble name to process (from download_manifest.json)",
    )
    p.add_argument(
        "--sigma-threshold",
        type=float,
        default=None,
        help="Detection threshold on w1 (units of sigma_local)",
    )
    p.add_argument(
        "--max-area",
        type=int,
        default=None,
        help="Max connected area (px) for a point source",
    )
    p.add_argument(
        "--mad-window",
        type=int,
        default=None,
        help="Sliding MAD window size (px)",
    )
    p.add_argument(
        "--sigma-stride",
        type=int,
        default=None,
        help="Sparse grid stride for sigma_map (default: 10, larger=faster)",
    )
    p.add_argument(
        "--debug-scales",
        action="store_true",
        default=None,
        help="Save all à trous scales as FITS (default from config or True)",
    )
    p.add_argument(
        "--no-debug-scales",
        action="store_false",
        dest="debug_scales",
        help="Disable saving à trous scale FITS files",
    )
    p.add_argument(
        "--peak-threshold-low",
        type=float,
        default=None,
        help="Peak threshold between low/mid bins (default: 1000)",
    )
    p.add_argument(
        "--peak-threshold-high",
        type=float,
        default=None,
        help="Peak threshold between mid/high bins (default: 2000)",
    )
    p.add_argument(
        "--peak-sigma-low",
        type=float,
        default=None,
        help="相对亮度下限阈值（peak/bg_rms，单位 σ）。与 --peak-sigma-high 同时给出时"
             "启用相对口径（跨目标可迁移），否则退回 peak 绝对阈值",
    )
    p.add_argument(
        "--peak-sigma-high",
        type=float,
        default=None,
        help="相对亮度上限阈值（peak/bg_rms，单位 σ）；>= 该值用 peak_radius_high",
    )
    p.add_argument(
        "--photocal",
        action="store_true",
        help="启用星表定标分档（需要 WCS；会联网查 VizieR II/293 并缓存）",
    )
    p.add_argument(
        "--mag-low",
        type=float,
        default=None,
        help="photocal: m_true < 此值 → peak_radius_high（默认 4.75）",
    )
    p.add_argument(
        "--mag-high",
        type=float,
        default=None,
        help="photocal: m_true < 此值 → peak_radius_mid（默认 5.80）",
    )
    p.add_argument(
        "--catalog-dir",
        default=None,
        help="photocal: 星表缓存目录（默认 <output_dir>/catalogs）",
    )
    p.add_argument(
        "--catalog-min-matches",
        type=int,
        default=None,
        help="photocal: 星表匹配对数低于此值则回退固定零点 ZP0_APERTURE=15.420（默认 5）",
    )
    p.add_argument(
        "--peak-radius-low",
        type=float,
        default=None,
        help="Mask radius for low-peak sources (default: 5.0 px)",
    )
    p.add_argument(
        "--peak-radius-mid",
        type=float,
        default=None,
        help="Mask radius for mid-peak sources (default: 10.0 px)",
    )
    p.add_argument(
        "--peak-radius-high",
        type=float,
        default=None,
        help="Mask radius for high-peak sources (default: 40.0 px)",
    )
    p.add_argument(
        "--refine-radius",
        type=float,
        default=None,
        help="Mask radius for all refine sources (default: 10.0 px)",
    )
    p.add_argument(
        "--bright-fill-method",
        default=None,
        help="Bright source fill method: biharmonic (default) or bg_noise",
    )
    p.add_argument(
        "--bright-fill-expand",
        type=int,
        default=None,
        help="Pixels to expand mask for bg_noise annulus (default: 3)",
    )
    p.add_argument(
        "--bright-fill-outlier-sigma",
        type=float,
        default=None,
        help="Outlier removal sigma for bg_noise annulus (default: 3.0)",
    )
    p.add_argument(
        "--inpaint-iters",
        type=int,
        default=None,
        help="Wavelet inpainting iterations (default: 10, 0=skip)",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Directory for output files (default from config or test_plots_real)",
    )
    args = p.parse_args()
    base_dir = Path(__file__).parent

    # ── Load params: CLI > config file > built-in defaults ──
    config_params = _load_preprocess_config(args.config)

    sigma_thr = (
        args.sigma_threshold
        if args.sigma_threshold is not None
        else config_params.get("sigma_threshold", 3.0)
    )
    max_a = (
        args.max_area
        if args.max_area is not None
        else config_params.get("max_area", 200)
    )
    mad_w = (
        args.mad_window
        if args.mad_window is not None
        else config_params.get("mad_window", 101)
    )
    sig_stride = (
        args.sigma_stride
        if args.sigma_stride is not None
        else config_params.get("sigma_stride", 10)
    )
    n_sc = config_params.get("n_scales", 5)
    det_thr = config_params.get("detection_threshold", 3.0)
    max_ell = config_params.get("max_ellipticity", 0.3)
    mask_rad_max = config_params.get("bright_mask_radius_max", 35)
    mask_rad_min = config_params.get("bright_mask_radius_min", 3)
    pk_thr_lo = (
        args.peak_threshold_low
        if args.peak_threshold_low is not None
        else config_params.get("peak_threshold_low", 1000.0)
    )
    pk_thr_hi = (
        args.peak_threshold_high
        if args.peak_threshold_high is not None
        else config_params.get("peak_threshold_high", 2000.0)
    )
    pk_sig_lo = (
        args.peak_sigma_low
        if args.peak_sigma_low is not None
        else config_params.get("peak_sigma_low")
    )
    pk_sig_hi = (
        args.peak_sigma_high
        if args.peak_sigma_high is not None
        else config_params.get("peak_sigma_high")
    )
    pk_r_lo = (
        args.peak_radius_low
        if args.peak_radius_low is not None
        else config_params.get("peak_radius_low", 5.0)
    )
    pk_r_mid = (
        args.peak_radius_mid
        if args.peak_radius_mid is not None
        else config_params.get("peak_radius_mid", 10.0)
    )
    pk_r_hi = (
        args.peak_radius_high
        if args.peak_radius_high is not None
        else config_params.get("peak_radius_high", 40.0)
    )
    ref_r = (
        args.refine_radius
        if args.refine_radius is not None
        else config_params.get("refine_radius", 10.0)
    )
    fill_method = (
        args.bright_fill_method
        if args.bright_fill_method is not None
        else config_params.get("bright_fill_method", "biharmonic")
    )
    fill_expand = (
        args.bright_fill_expand
        if args.bright_fill_expand is not None
        else config_params.get("bright_fill_expand", 3)
    )
    fill_sigma = (
        args.bright_fill_outlier_sigma
        if args.bright_fill_outlier_sigma is not None
        else config_params.get("bright_fill_outlier_sigma", 3.0)
    )
    ring_area_min = config_params.get("ring_min_area", 5)
    ring_area_max = config_params.get("ring_max_area", 1000)
    n_iter = (
        args.inpaint_iters
        if args.inpaint_iters is not None
        else config_params.get("n_inpaint_iters", 10)
    )
    lam_w1 = config_params.get("inpaint_lambda_w1", 0.3)
    lam_w2 = config_params.get("inpaint_lambda_w2", 0.3)
    n_refine = config_params.get("n_refine_iters", 1)
    refine_det_thr = config_params.get("refine_detection_threshold", 2.5)
    debug_scales = (
        args.debug_scales
        if args.debug_scales is not None
        else config_params.get("debug_scales", True)
    )

    scale_output_dir = (
        args.output_dir
        if args.output_dir is not None
        else config_params.get("output_dir", str(base_dir / "test_plots_real"))
    )

    print(f"Parameters: sigma_thr={sigma_thr} max_area={max_a} mad_win={mad_w} sigma_stride={sig_stride} n_scales={n_sc}")
    print(f"  detection_thr={det_thr} max_roundness={max_ell} mask_radius=[{mask_rad_min},{mask_rad_max}]")
    print(f"  peak bins: <{pk_thr_lo}→{pk_r_lo}, {pk_thr_lo}-{pk_thr_hi}→{pk_r_mid}, ≥{pk_thr_hi}→{pk_r_hi}, refine→{ref_r}")
    print(f"  bright fill: {fill_method}" + (f" expand={fill_expand} outlier_sigma={fill_sigma}" if fill_method == "bg_noise" else ""))
    print(f"  inpaint_iters={n_iter} lam_w1={lam_w1} lam_w2={lam_w2}")
    print(f"Debug: scales={debug_scales}, output_dir={scale_output_dir}")

    # ── Resolve output directory ──
    from pathlib import Path as _Path
    preprocess_out = _Path(scale_output_dir) / "preprocess"

    # ── Find bubble in manifest ──
    manifest_path = base_dir / "test_plots_real" / "images" / "download_manifest.json"
    if not manifest_path.exists():
        manifest_path = base_dir / "real_data" / "download_manifest.json"  # legacy
    with open(manifest_path) as f:
        manifest = json.load(f)
    entry = [e for e in manifest if e["name"] == args.name]
    if not entry:
        raise SystemExit(f"{args.name} not found in download_manifest.json")
    entry = entry[0]

    fits_path = _Path(entry["fits_science"])
    if not fits_path.is_absolute():
        fits_path = base_dir / fits_path

    # ── Build config dict for preprocess_single_bubble ──
    pp_config = {
        "sigma_threshold": sigma_thr,
        "max_area": max_a,
        "mad_window": mad_w,
        "sigma_stride": sig_stride,
        "n_scales": n_sc,
        "detection_threshold": det_thr,
        "max_ellipticity": max_ell,
        "bright_mask_radius_max": mask_rad_max,
        "bright_mask_radius_min": mask_rad_min,
        "peak_threshold_low": pk_thr_lo,
        "peak_threshold_high": pk_thr_hi,
        "peak_sigma_low": pk_sig_lo,
        "peak_sigma_high": pk_sig_hi,
        "photocal": bool(args.photocal),
        "mag_low": (args.mag_low if args.mag_low is not None else config_params.get("mag_low", 4.75)),
        "mag_high": (args.mag_high if args.mag_high is not None else config_params.get("mag_high", 5.80)),
        "catalog_dir": (args.catalog_dir if args.catalog_dir is not None else config_params.get("catalog_dir")),
        "catalog_min_matches": (args.catalog_min_matches if args.catalog_min_matches is not None
                                else config_params.get("catalog_min_matches", 5)),
        "peak_radius_low": pk_r_lo,
        "peak_radius_mid": pk_r_mid,
        "peak_radius_high": pk_r_hi,
        "refine_radius": ref_r,
        "bright_fill_method": fill_method,
        "bright_fill_expand": fill_expand,
        "bright_fill_outlier_sigma": fill_sigma,
        "ring_min_area": ring_area_min,
        "ring_max_area": ring_area_max,
        "n_inpaint_iters": n_iter,
        "inpaint_lambda_w1": lam_w1,
        "inpaint_lambda_w2": lam_w2,
        "n_refine_iters": n_refine,
        "refine_detection_threshold": refine_det_thr,
        "debug_scales": debug_scales,
        "output_dir": scale_output_dir if debug_scales else None,
    }

    summary = preprocess_single_bubble(args.name, fits_path, preprocess_out, pp_config)
    elapsed = summary["elapsed_sec"]

    print(f"\n{'='*50}")
    print(f"{args.name} Preprocessing Results")
    print(f"{'='*50}")
    print(f"Point sources detected: {summary['n_sources']}")
    print(f"σ_map mean: {summary['sigma_mean']:.4f}")
    print(f"σ_map median: {summary['sigma_median']:.4f}")
    print(f"Execution time: {elapsed:.1f}s")
    print(f"Cleaned: {summary['cleaned_path']}")
    print(f"Sigma:   {summary['sigma_path']}")
    print(f"{'='*50}")
