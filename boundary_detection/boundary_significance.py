"""稳定区显著性：与 boundary_contrast 同口径的噪声传播。

背景
----
``extract_circle_boundary`` 里的 ``boundary_contrast`` 是在**平滑后**的极坐标图上算的：

* ``polar_smooth`` = 径向高斯（σ_r = smoothing_fwhm / 2.355，mode='mirror'）
                     + 角向高斯（σ_θ = cost_map_smoothing_sigma / 2.355，mode='wrap'）
* 条带：内 ``polar_smooth[bi-w:bi]``（w 行均值）、外 ``polar_smooth[bi:bi+w+1]``
  （w+1 行均值，含 bi 本身），``w = contrast_strip_width``
* ``boundary_contrast = median_θ(外层均值 − 内层均值)``

分母若直接用**未平滑**误差图的中位数，分子经过条带平均 + 两级平滑 + 360 角中位，
分母一个都没有，两者不可比（本项目实测：N131 真边界算成 3.3，N81 假边界 0.5–3.8，
落在同一区间）。

本模块按同一套权重传播噪声
--------------------------
对比度是图像的线性泛函 ``d(θ) = Σ_r W(r; θ)·polar_smooth(r, θ)``，因为平滑也是线性的，
``d = Σ_r (W ⊛ K)(r, θ)·I(r, θ)``。噪声独立时

    Var[d(θ)] = Σ_r (W ⊛ K)(r, θ)² · σ(r, θ)²

于是

* ``SE(θ)``、``SE_med = 1.253·median(SE)/sqrt(N_eff)``，``N_eff = n_angle/(2√π σ_θ)``
* ``SNR_consist = c / SE_med``（台阶 / 台阶自身的噪声）
* ``f_sig = mean_θ(|d(θ)| > k·SE(θ))`` —— **边界在多大比例的角度上真的存在**

``f_sig`` 是本项目的结构判据：真实气泡边界在几乎所有角度都成立；局部假边界（例如
N81 外圈 120–160 px 的弥散包层）虽然对比度可达真边界的 4–5 倍噪声、SNR 仍显著，
但只在部分角度成立，``f_sig`` 落在 0.47–0.83，而真实边界 ≥0.86。
"""

from typing import Dict, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = [
    "N_EFF_SUMMARY_FACTOR",
    "strip_weight_matrix",
    "region_significance",
]

#: median → sum 的高斯一致性系数（median = 0.6745σ ⇒ 1/0.6745 ≈ 1.4826 用于方差；
#: 这里是「N 个独立角度的均值标准误」的有限样本修正 1.253 = sqrt(π/2)）
N_EFF_SUMMARY_FACTOR = 1.253


def strip_weight_matrix(
    n_rows: int,
    n_angles: int,
    boundary: np.ndarray,
    strip_width: int = 4,
    rising_edge: bool = True,
) -> np.ndarray:
    """构造对比度算子 W（与 ``extract_circle_boundary`` 的条带定义完全一致）。

    Parameters
    ----------
    n_rows : int
        极坐标 ROI 的半径行数。
    n_angles : int
        角度数（通常 360）。
    boundary : np.ndarray
        每角度的边界半径（ROI 行坐标，float）。
    strip_width : int
        条带半宽 w：内侧取 [bi-w, bi)，外侧取 [bi, bi+w]。
    rising_edge : bool
        True = 内暗外亮，contrast = outer − inner；False 取反。

    Returns
    -------
    np.ndarray, shape (n_rows, n_angles)
    """
    W = np.zeros((n_rows, n_angles), dtype=float)
    if n_rows <= 0 or n_angles <= 0:
        return W
    b = np.clip(np.round(np.asarray(boundary, dtype=float)).astype(int), 0, n_rows - 1)
    sign = 1.0 if rising_edge else -1.0
    for j in range(n_angles):
        bi = int(b[j])
        a = max(0, bi - strip_width)
        c = min(n_rows, bi + strip_width + 1)
        if c - a < 2 or bi <= a or c <= bi:
            continue
        W[a:bi, j] = -sign / (bi - a)
        W[bi:c, j] = sign / (c - bi)
    return W


def region_significance(
    polar_smooth: np.ndarray,
    polar_sigma: Optional[np.ndarray],
    boundary: np.ndarray,
    sigma_radial: float,
    sigma_angular: float,
    strip_width: int = 4,
    k_sigma: float = 3.0,
    rising_edge: bool = True,
) -> Optional[Dict]:
    """一个候选边界的对比度、一致口径 SNR 与角度完整度。

    Parameters
    ----------
    polar_smooth : np.ndarray
        ``extract_circle_boundary`` 返回的平滑极坐标 ROI，shape (n_rows, n_angles)。
    polar_sigma : np.ndarray or None
        同一 ROI 的逐像素 1σ 误差（未平滑），shape 同 polar_smooth。
        None 时无法做一致口径估计，返回 None。
    boundary : np.ndarray
        每角度边界半径（ROI 行坐标）。
    sigma_radial, sigma_angular : float
        与 ``polar_smooth`` 一致的高斯平滑 σ（**不是** FWHM）。
    strip_width : int
        条带半宽，与 ``contrast_strip_width`` 一致。
    k_sigma : float
        ``f_sig`` 的判据倍数（默认 3）。
    rising_edge : bool
        与 ``detect_rising_edge`` 一致。

    Returns
    -------
    dict or None
        ``contrast``, ``f_sig``, ``snr_consist``, ``se_median``, ``se_angle_median``
    """
    if polar_sigma is None or polar_smooth is None:
        return None
    pol = np.asarray(polar_smooth, dtype=float)
    sig = np.asarray(polar_sigma, dtype=float)
    if pol.shape != sig.shape or pol.ndim != 2:
        return None

    n_rows, n_angles = pol.shape
    W = strip_weight_matrix(n_rows, n_angles, boundary, strip_width, rising_edge)

    d = np.nansum(W * pol, axis=0)
    contrast = float(np.median(d))

    # 同一套线性算子作用在噪声权重上：w_eff = W ⊛ K
    w_eff = W
    if sigma_radial > 0:
        w_eff = gaussian_filter1d(w_eff, sigma=sigma_radial, axis=0, mode="mirror")
    if sigma_angular > 0:
        w_eff = gaussian_filter1d(w_eff, sigma=sigma_angular, axis=1, mode="wrap")

    se_angle = np.sqrt(np.nansum((w_eff ** 2) * (sig ** 2), axis=0))

    n_eff = n_angles / (2.0 * np.sqrt(np.pi) * sigma_angular) if sigma_angular > 0 else float(n_angles)
    n_eff = max(n_eff, 1.0)
    se_median = float(N_EFF_SUMMARY_FACTOR * np.median(se_angle) / np.sqrt(n_eff))

    snr = float(contrast / se_median) if se_median > 0 else float("inf")
    with np.errstate(invalid="ignore", divide="ignore"):
        f_sig = float(np.mean(np.abs(d) > k_sigma * se_angle))

    return {
        "contrast": contrast,
        "se_angle_median": float(np.median(se_angle)),
        "f_sig": f_sig,
        "snr_consist": snr,
        "se_median": se_median,
        "n_eff_angles": n_eff,
    }
