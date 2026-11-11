"""Bootstrap resampling for boundary uncertainty estimation.

Provides per-angle 1σ uncertainty by generating N noise realizations,
re-running boundary detection on each, and computing the standard
deviation of detected radii across realizations.
"""

import numpy as np
from typing import Optional, Dict
import logging
import multiprocessing as mp

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

logger = logging.getLogger("hii_boundary.bootstrap")


def remove_outliers_mad(data: np.ndarray, k: float = 3.0) -> np.ndarray:
    """使用 MAD 方法去除 outlier，返回逐行布尔掩码。

    对每行计算其与整体中位数的偏差，使用 MAD 检测 outlier 行。

    Parameters
    ----------
    data : np.ndarray
        2D 数组，形状 (n_iterations, n_angles)
    k : float
        MAD 阈值，默认 3.0

    Returns
    -------
    np.ndarray
        1D 布尔掩码，形状 (n_iterations,)，True 表示保留，False 表示 outlier
    """
    # 计算每行的中位数（聚合为行级别指标）
    row_medians = np.median(data, axis=1)

    # 计算整体中位数和 MAD
    global_median = np.median(row_medians)
    mad = np.median(np.abs(row_medians - global_median))

    # 计算修正 z-score
    epsilon = 1e-10  # 避免除零
    modified_z = 0.6745 * (row_medians - global_median) / (mad + epsilon)

    # 返回掩码：|z| <= k 为保留
    return np.abs(modified_z) <= k



def _pairwise_rms(a: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    """逐角 RMS 距离矩阵（行两两）。"""
    if b is None:
        b = a
    aa = np.einsum('ij,ij->i', a, a)
    bb = np.einsum('ij,ij->i', b, b)
    d2 = aa[:, None] + bb[None, :] - 2.0 * (a @ b.T)
    np.maximum(d2, 0.0, out=d2)
    return np.sqrt(d2 / a.shape[1])


def _mean_shift(points: np.ndarray, h: float, max_iter: int = 100,
                tol: float = 1e-4) -> np.ndarray:
    x = points.copy()
    for _ in range(max_iter):
        d = _pairwise_rms(x)
        w = np.exp(-0.5 * (d / h) ** 2)
        xn = (w @ x) / w.sum(axis=1, keepdims=True)
        shift = float(np.sqrt(np.mean((xn - x) ** 2, axis=1)).max())
        x = xn
        if shift < tol:
            break
    return x


def _peak_labels(x: np.ndarray, h: float) -> np.ndarray:
    """把收敛点按单链接层次聚类归并成峰（阈值 0.5h），按成员数从多到少编号。

    收敛点之间的残余距离来自 mean-shift 早停与浮点误差（典型 0.05–0.3 px）；
    若用固定半径的贪心归并，稍大的残差会把一个峰拆成许多单点簇，
    导致"众数族"只剩 1 个成员。单链接聚类对残差更稳健。
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    n = len(x)
    if n < 2:
        return np.zeros(n, dtype=int)
    d = _pairwise_rms(x)
    z = linkage(squareform(d, checks=False), method="single")
    raw = fcluster(z, t=0.5 * h, criterion="distance")
    sizes = np.bincount(raw)
    order = np.argsort(-sizes[1:]) + 1
    remap = {int(lab): k for k, lab in enumerate(order)}
    return np.array([remap.get(int(v), -1) for v in raw], dtype=int)


def cluster_boundary_modes(boundaries: np.ndarray,
                           reference: Optional[np.ndarray] = None,
                           k_neighbors: int = 5,
                           n_bandwidths: int = 1,
                           bandwidth_range=(1.0, 1.0),
                           ) -> Dict:
    """在形状空间里找边界众数（self-tuning 带宽 + mean-shift + 平台检验）。

    不预设“多近算同一条边界”的绝对阈值：带宽取样本到第 k 近邻距离的
    中位数 σ0（样本自身的逐角抖动尺度）。bandwidth_range/n_bandwidths
    可改为扫描多个带宽做平台检验（runs/2026-11-10-mad-redesign 已验证
    [0.5, 3]σ0 内众数半径变化 ≤0.07 px，除 S141 外）。

    Parameters
    ----------
    boundaries : np.ndarray, shape (n, n_angles)
        每次 bootstrap 迭代的逐角半径。
    reference : np.ndarray, optional
        clean 单次探测的边界。给定则取“包含该解的那一族”为众数族
        （锚定众数）；否则取成员最多的族。
    k_neighbors : int
        自估尺度用的近邻序号（默认 5）。
    n_bandwidths : int
        带宽扫描档数。

    Returns
    -------
    dict
        mask : 布尔数组，众数族成员
        boundary : 族内逐角中位数
        sigma : 族内逐角标准差
        share : 族成员占比 = len(mask) / n
        bandwidth_ratio : 最终带宽 / σ0
        n_modes : 该带宽下识别的峰数（≥2 成员）
        mode_sizes : 各峰成员数（降序）
        scale : σ0
    """
    boundaries = np.atleast_2d(np.asarray(boundaries, dtype=float))
    n = len(boundaries)
    all_mask = np.ones(n, dtype=bool)
    if n < 3:
        return dict(mask=all_mask, boundary=np.median(boundaries, axis=0),
                    sigma=np.std(boundaries, axis=0), share=1.0,
                    bandwidth_ratio=1.0, n_modes=1, mode_sizes=[n], scale=0.0)

    d = _pairwise_rms(boundaries)
    k = int(min(max(k_neighbors, 1), n - 1))
    kth = np.sort(d, axis=1)[:, k]
    scale = float(np.median(kth))
    if not np.isfinite(scale) or scale <= 0:
        # 所有迭代逐位相同（或数值上无差别）
        return dict(mask=all_mask, boundary=np.median(boundaries, axis=0),
                    sigma=np.std(boundaries, axis=0), share=1.0,
                    bandwidth_ratio=1.0, n_modes=1, mode_sizes=[n], scale=scale)

    hs = np.linspace(bandwidth_range[0], bandwidth_range[1], n_bandwidths) * scale
    masks = []
    infos = []
    for h in hs:
        x = _mean_shift(boundaries, float(h))
        labels = _peak_labels(x, float(h))
        sizes = np.bincount(labels[labels >= 0])
        if reference is not None:
            target = np.asarray(reference, dtype=float)
            best_label, best_dist = None, np.inf
            for lab in range(len(sizes)):
                m = labels == lab
                if not np.any(m):
                    continue
                dist = float(np.sqrt(np.mean((np.median(boundaries[m], axis=0) - target) ** 2)))
                if dist < best_dist:
                    best_label, best_dist = lab, dist
            mask = labels == best_label if best_label is not None else all_mask
        else:
            mask = labels == int(np.argmax(sizes)) if len(sizes) else all_mask
        masks.append(mask)
        infos.append(dict(h=float(h), n_modes=int(np.sum(sizes >= 2)),
                          mode_sizes=[int(v) for v in np.sort(sizes)[::-1]],
                          n_members=int(mask.sum())))

    # 平台检验：族大小随带宽饱和后不再增长；取“刚达到饱和的最小带宽”
    # （不预设像素阈值——平台起点由族大小自己决定，避免大带宽过度合并）
    sizes = np.array([m.sum() for m in masks])
    best_i = int(np.argmax(sizes == sizes.max()))

    mask = masks[best_i]
    members = boundaries[mask]
    return dict(mask=mask,
                boundary=np.median(members, axis=0),
                sigma=np.std(members, axis=0),
                share=float(mask.sum()) / n,
                bandwidth_ratio=float(hs[best_i] / scale),
                n_modes=infos[best_i]['n_modes'],
                mode_sizes=infos[best_i]['mode_sizes'],
                scale=scale)


# 子进程全局变量，由 _init_pool 设置
# 这些参数由 bootstrap 自己传入（大数组/显示/椭圆专用），不进入算法参数透传
_ALGO_EXCLUDED = {
    'data', 'xc', 'yc', 'rmax', 'error_map', 'showfile', 'show_diagnostics',
    'use_fractional_scan', 'fractional_rmax', 'ellipse',
    'stability_threshold', 'max_iterations', 'consecutive_stable',
}


def algo_param_keys():
    """返回 bootstrap 需要透传给 find_stable_boundary 的参数名。

    从函数签名推导，避免硬编码清单漏参数：历史清单曾漏掉
    ``cost_normalization`` / ``significance_*`` / ``selection_weight_*``，
    使 bootstrap 迭代退回函数默认值、与单次检测口径不一致。
    """
    import inspect

    from .find_stable_boundary import find_stable_boundary

    return [k for k in inspect.signature(find_stable_boundary).parameters
            if k not in _ALGO_EXCLUDED]


_shared_data = {}


def _init_pool(data: np.ndarray, error_map: np.ndarray, algo_params: dict,
               clean_image: Optional[np.ndarray] = None):
    """子进程初始化：接收大数组作为全局变量。

    在 Pool 创建时调用一次，大数组通过此函数传递给子进程，
    避免每个任务都序列化大数组。
    """
    global _shared_data
    _shared_data = {
        'data': data,
        'error_map': error_map,
        'algo_params': algo_params,
    }
    if clean_image is not None:
        _shared_data['clean_image'] = clean_image


def _run_one_bootstrap(args: tuple) -> tuple:
    """单次 bootstrap 迭代（顶层函数，支持 pickle）。

    从 _shared_data 全局变量获取大数组，只接收小参数。

    Parameters
    ----------
    args : tuple
        (i, xc, yc, rmax, base_image_type, seed)
        - i: 迭代索引
        - xc, yc: 中心坐标
        - rmax: 最大搜索半径
        - base_image_type: 'clean' 或 'noisy'
        - seed: 随机种子

    Returns
    -------
    tuple : (i, boundary_radii, has_stable, metrics)
        metrics = (mean_cost, total_cost, boundary_contrast, mean_radius)，
        选中边界在**本迭代自身噪声实现**的 cost map 上的代价与对比度。
    """
    from .find_stable_boundary import find_stable_boundary

    i, xc, yc, rmax, base_image_type, seed = args

    # 从全局变量获取大数组
    data = _shared_data['data']
    error_map = _shared_data['error_map']
    algo_params = _shared_data['algo_params']

    # 根据场景选择基础图像
    if base_image_type == 'clean':
        base_image = _shared_data.get('clean_image', data)
    else:
        base_image = data

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, error_map)
    boot_image = base_image + noise

    result = find_stable_boundary(
        data=boot_image, xc=xc, yc=yc, rmax=rmax,
        error_map=error_map, **algo_params,
    )
    # 逐迭代评估指标：本迭代自身 cost map 下的 DP 解代价（用于评估 MAD 剔除合理性）。
    # scan 方法的顶层无 mean_cost/total_cost，在选中稳定区的 _extract_result 里
    # （mid rmin 的 extract，与最终边界同源）；iterative 方法在顶层。
    _ex = result.get('_extract_result') or {}
    _radii = result.get('boundary_radii')
    metrics = (
        float(result.get('mean_cost', _ex.get('mean_cost', np.nan))),
        float(result.get('total_cost', _ex.get('total_cost', np.nan))),
        float(result.get('boundary_contrast', _ex.get('boundary_contrast', np.nan))),
        float(np.mean(_radii)) if _radii is not None else np.nan,
    )
    return i, result['boundary_radii'], result.get('has_stable_region', True), metrics


def bootstrap_boundary_uncertainty(
    data: np.ndarray,
    xc: float,
    yc: float,
    rmax: float,
    *,
    n_bootstrap: int = 100,
    n_workers: int = 1,  # 进程数，1=单进程（默认），>1=多进程并行
    error_map: Optional[np.ndarray] = None,
    clean_image: Optional[np.ndarray] = None,
    seed: int = 42,
    **kwargs,
) -> Dict:
    """Estimate per-angle boundary uncertainty via parametric bootstrap.

    Parameters
    ----------
    data : np.ndarray
        The current image (may be noisy or clean).
    xc, yc : float
        Center coordinates (pixels).
    rmax : float
        Maximum search radius.
    n_bootstrap : int
        Number of bootstrap iterations (default 100).
    n_workers : int
        Number of parallel worker processes.  1 (default) = sequential;
        >1 = multiprocessing.Pool with that many workers.
    error_map : np.ndarray or None
        Per-pixel 1σ measurement uncertainty.  If None, scenario C
        (no uncertainty estimation possible).
    clean_image : np.ndarray or None
        Noise-free reference image.  If provided, scenario A:
        bootstrap adds fresh noise to the clean image directly.
        If None and error_map is not None, scenario B:
        bootstrap adds noise on top of the already-noisy data,
        and a √2 correction is applied.
    seed : int
        Random seed for reproducibility.
    **kwargs
        Forwarded to ``find_stable_boundary``.

    Returns
    -------
    dict with keys:
        boundary_radii : (360,) ndarray — boundary from original image
        boundary_angles : (360,) ndarray — angle array in radians
        boundary_uncertainty : (360,) ndarray or None — 1σ per angle
        bootstrap_boundaries : (N, 360) ndarray — all N boundaries
        scenario : str — 'A', 'B', or 'C'
        correction_applied : bool
        mean_uncertainty : float or None
        max_uncertainty : float or None
    """
    from .find_stable_boundary import find_stable_boundary

    # Detect scenario
    if error_map is None:
        scenario = 'C'
        correction = 1.0
    elif clean_image is not None:
        scenario = 'A'
        correction = 1.0
    else:
        scenario = 'B'
        correction = 1.0 / np.sqrt(2.0)

    # Detect boundary from the original image
    orig_result = find_stable_boundary(
        data=data, xc=xc, yc=yc, rmax=rmax,
        error_map=error_map, **kwargs,
    )
    boundary_radii = orig_result['boundary_radii']
    boundary_angles = orig_result['boundary_angles']

    if scenario == 'C':
        logger.info("Bootstrap: scenario C (no error_map), skipping")
        return {
            'boundary_radii': boundary_radii,
            'boundary_angles': boundary_angles,
            'boundary_uncertainty': None,
            'bootstrap_boundaries': np.empty((0, len(boundary_radii))),
            'scenario': 'C',
            'correction_applied': False,
            'mean_uncertainty': None,
            'max_uncertainty': None,
        }

    # Run bootstrap
    n_angles = len(boundary_radii)
    all_boundaries = np.empty((n_bootstrap, n_angles))
    all_has_stable = np.ones(n_bootstrap, dtype=bool)
    all_mean_cost = np.full(n_bootstrap, np.nan)
    all_total_cost = np.full(n_bootstrap, np.nan)
    all_contrast = np.full(n_bootstrap, np.nan)
    all_mean_radius = np.full(n_bootstrap, np.nan)

    base_image_type = 'clean' if scenario == 'A' else 'noisy'

    # 准备算法参数（只包含 kwargs 中实际传入的参数，None 不覆盖默认值）
    # 注意：outlier_removal 和 outlier_k 不在此列表中，它们只在 detect_hii_boundary.py 中使用
    _algo_keys = algo_param_keys()
    algo_params = {k: v for k in _algo_keys
                   if (v := kwargs.get(k)) is not None}

    # 构建任务参数（只包含小参数，不包含大数组）
    task_args = [
        (i, xc, yc, rmax, base_image_type, seed + i)
        for i in range(n_bootstrap)
    ]

    logger.info("Bootstrap: %d iterations, scenario %s, n_workers=%d",
                n_bootstrap, scenario, n_workers)

    if n_workers <= 1:
        # 单进程：直接循环（保持向后兼容）
        _init_pool(data, error_map, algo_params, clean_image=clean_image)
        try:
            for args in tqdm(task_args, desc="Bootstrap"):
                i, boundary, has_stable, (mc, tc, con, mr) = _run_one_bootstrap(args)
                all_boundaries[i] = boundary
                all_has_stable[i] = has_stable
                all_mean_cost[i] = mc
                all_total_cost[i] = tc
                all_contrast[i] = con
                all_mean_radius[i] = mr
        finally:
            global _shared_data
            _shared_data = {}
    else:
        try:
            with mp.Pool(
                processes=n_workers,
                initializer=_init_pool,
                initargs=(data, error_map, algo_params, clean_image)
            ) as pool:
                for i, boundary, has_stable, (mc, tc, con, mr) in tqdm(
                    pool.imap(_run_one_bootstrap, task_args),
                    total=n_bootstrap,
                    desc="Bootstrap"
                ):
                    all_boundaries[i] = boundary
                    all_has_stable[i] = has_stable
                    all_mean_cost[i] = mc
                    all_total_cost[i] = tc
                    all_contrast[i] = con
                    all_mean_radius[i] = mr
        except Exception as e:
            logger.error("Bootstrap parallel failed: %s", e)
            raise

    # 筛选有稳定区域的 bootstrap 结果
    n_valid = int(np.sum(all_has_stable))
    n_filtered = n_bootstrap - n_valid
    valid_boundaries = all_boundaries[all_has_stable]

    if n_filtered > 0:
        logger.info("Bootstrap: filtered %d/%d iterations without stable region",
                    n_filtered, n_bootstrap)

    if n_valid == 0:
        # 所有迭代都没有稳定区域，使用全部结果（降级处理）
        logger.warning("Bootstrap: no iteration has stable region, using all results")
        valid_boundaries = all_boundaries
        n_valid = n_bootstrap

    sigma_raw = np.std(valid_boundaries, axis=0)
    sigma = sigma_raw * correction

    mean_sigma = float(np.mean(sigma))
    max_sigma = float(np.max(sigma))

    logger.info("Bootstrap: done — %d valid iterations, mean σ=%.2f px, max σ=%.2f px (scenario %s)",
                  n_valid, mean_sigma, max_sigma, scenario)

    return {
        'boundary_radii': boundary_radii,
        'boundary_angles': boundary_angles,
        'boundary_uncertainty': sigma,
        'bootstrap_boundaries': all_boundaries,
        'bootstrap_has_stable': all_has_stable,
        'bootstrap_metrics': {
            'mean_cost': all_mean_cost,
            'total_cost': all_total_cost,
            'boundary_contrast': all_contrast,
            'mean_radius': all_mean_radius,
        },
        'n_valid_bootstrap': n_valid,
        'n_filtered_bootstrap': n_filtered,
        'scenario': scenario,
        'correction_applied': correction != 1.0,
        'mean_uncertainty': mean_sigma,
        'max_uncertainty': max_sigma,
    }
