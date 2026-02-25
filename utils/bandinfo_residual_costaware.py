"""
Resizeentropy_safe_bandinfo_residual.py

What this module does
---------------------
Builds a multi-resolution pyramid from an input image, then estimates a per-resolution "band information"
signal that can be used to choose Instant-NGP hash-grid resolutions (or any geometric multi-scale schedule).

Key band-information method (requested)
---------------------------------------
For each adjacent pair of pyramid resolutions (high -> low):

  1) Downsample the high-res image to the next lower resolution in the geometric sequence.
  2) Upsample that low-res image back to the high-res resolution using **nearest neighbor**.
  3) Compute the residual:  residual = high - upsample_nn(low).
  4) Estimate the entropy of the residual (per-channel, empirical histogram).

This is essentially a Laplacian-pyramid-style "new detail not explained by the coarser level"
under a *piecewise-constant* predictor (nearest-neighbor upsampling).

Important notes
---------------
- By default, the **downsample** step uses a lightweight binomial blur + bilinear resize (antialias)
  to avoid aliasing. The **upsample** is nearest-neighbor as requested.
- If you enable `all_nearest=True`, then both downsample and upsample are nearest-neighbor.
  This is fast, but will generally introduce aliasing, and the residual entropy may be inflated
  by sampling artifacts (which may or may not be desirable for your scheduler).

Compatibility
-------------
- You can still use the older "delta entropy between pyramid levels" method by setting
  `band_info_method="delta_entropy"`.

Dependencies
------------
- torch (required)
- numpy (required)
- cv2 (optional; only for CPU pre-downscale of huge arrays)
"""

import math
from typing import Union, Optional, Literal, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F

# Optional: used only for CPU pre-downscale. If unavailable, code still works.
try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


# ----------------------------
# Hash collision weighting
# ----------------------------
def _hash_weight(
    resolutions_t: torch.Tensor,
    hash_size: int,
    grid_dim: int,
    mode: Literal["efficiency", "marginal"] = "efficiency",
    min_weight: float = 1e-4,
) -> torch.Tensor:
    """
    Simple hash-collision / load-factor weighting.
    - "efficiency": expected unique fraction per slot (rough proxy)
    - "marginal": marginal gain proxy normalized to [0,1]
    """
    T = float(hash_size)
    N = resolutions_t.clamp_min(1.0)
    n = N.pow(float(grid_dim))  # ~ N^d (number of distinct grid keys)
    x = n / T  # load factor

    if mode == "efficiency":
        w = (1.0 - torch.exp(-x)) / (x + 1e-12)
    elif mode == "marginal":
        w = (grid_dim * n * torch.exp(-x))
        w = w / (w.max() + 1e-12)
    else:
        raise ValueError(f"Unknown mode={mode}")

    return w.clamp_min(min_weight)


# ----------------------------
# Cost model: trainable hash-table entries per level
# ----------------------------
def _level_cost_entries(
    resolutions_t: torch.Tensor,
    grid_dim: int,
    hash_size: Optional[int],
) -> torch.Tensor:
    """Per-level trainable table entries.

    Under a uniform-hash assumption (and matching common NGP implementations):
      cost(res) = min(hash_size, res^grid_dim)

    If hash_size is None, we assume a dense grid (no hash cap):
      cost(res) = res^grid_dim
    """
    r = resolutions_t.round().clamp_min(1.0)
    dense = r.pow(float(grid_dim)).to(torch.int64)
    if hash_size is None:
        return dense
    cap = torch.tensor(int(hash_size), device=resolutions_t.device, dtype=torch.int64)
    return torch.minimum(dense, cap)


def _dp_minmax_equalize_info_with_budget(
    band_info: np.ndarray,
    cost: np.ndarray,
    num_levels: int,
    end_idx: int,
    budget: int,
    dp_iters: int = 32,
) -> Tuple[Optional[np.ndarray], float, int]:
    """Discrete min-max DP with a cost budget.

    Select `num_levels` increasing indices i_0 < ... < i_{L-1} where:
      - i_0 is fixed to 0
      - i_{L-1} is fixed to end_idx
      - sum(cost[i_k]) <= budget
      - minimize max_k |seg_k - target|, where
            seg_k = cum[i_k] - cum[i_{k-1}]  (k=1..L-1)
        and target is the mean segment info over [0..end_idx].

    Returns (idx, t_best, total_cost). idx is None if infeasible.
    """
    L = int(num_levels)
    if L < 2:
        raise ValueError("num_levels must be >= 2")
    if end_idx < (L - 1):
        return None, float("inf"), 0

    bi = np.asarray(band_info[: end_idx + 1], dtype=np.float64)
    cs = np.asarray(cost[: end_idx + 1], dtype=np.int64)
    cum = np.cumsum(bi)

    total_seg = float(cum[end_idx] - cum[0])
    if not np.isfinite(total_seg):
        return None, float("inf"), 0
    target = total_seg / float(L - 1)

    INF = np.int64(2**62)

    # Necessary feasibility check ignoring segment constraints.
    min_cost = int(cs[0] + cs[end_idx])
    if L > 2:
        min_cost += int(np.sum(cs[1 : (L - 1)]))
    if min_cost > int(budget):
        return None, float("inf"), 0

    def feasible(t: float) -> bool:
        dp_prev = np.full(end_idx + 1, INF, dtype=np.int64)
        dp_prev[0] = cs[0]
        for l in range(2, L + 1):
            dp_new = np.full(end_idx + 1, INF, dtype=np.int64)
            j_min = l - 1
            for j in range(j_min, end_idx + 1):
                best = INF
                for p in range(l - 2, j):
                    if dp_prev[p] >= best:
                        continue
                    seg = float(cum[j] - cum[p])
                    if abs(seg - target) <= t:
                        v = dp_prev[p] + cs[j]
                        if v < best:
                            best = v
                dp_new[j] = best
            dp_prev = dp_new
        return bool(dp_prev[end_idx] <= np.int64(budget))

    lo, hi = 0.0, max(0.0, total_seg)
    if not feasible(hi):
        return None, float("inf"), 0
    for _ in range(int(dp_iters)):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    t_best = float(hi)

    # Re-run to recover a min-cost path at t_best.
    parents = np.full((L + 1, end_idx + 1), -1, dtype=np.int64)
    dp_prev = np.full(end_idx + 1, INF, dtype=np.int64)
    dp_prev[0] = cs[0]
    parents[1, 0] = -1

    for l in range(2, L + 1):
        dp_new = np.full(end_idx + 1, INF, dtype=np.int64)
        j_min = l - 1
        for j in range(j_min, end_idx + 1):
            best = INF
            best_p = -1
            for p in range(l - 2, j):
                if dp_prev[p] >= best:
                    continue
                seg = float(cum[j] - cum[p])
                if abs(seg - target) <= t_best:
                    v = dp_prev[p] + cs[j]
                    if v < best:
                        best = v
                        best_p = p
            dp_new[j] = best
            parents[l, j] = best_p
        dp_prev = dp_new

    total_cost = int(dp_prev[end_idx])
    if total_cost > int(budget) or total_cost >= int(INF):
        return None, float("inf"), 0

    idx = np.zeros(L, dtype=np.int64)
    idx[L - 1] = int(end_idx)
    cur = int(end_idx)
    for l in range(L, 1, -1):
        p = int(parents[l, cur])
        if p < 0:
            return None, float("inf"), 0
        idx[l - 2] = p
        cur = p

    return idx, t_best, total_cost


# ----------------------------
# Helpers: normalize shapes -> BCHW
# ----------------------------
def _to_bchw_torch(img: Union[np.ndarray, torch.Tensor], device: torch.device) -> torch.Tensor:
    """
    Accepts HW, HWC, CHW, BCHW, BHWC. Returns BCHW on `device`.
    Does NOT force float; preserves dtype until later.
    """
    if isinstance(img, np.ndarray):
        x = torch.from_numpy(img)
    elif isinstance(img, torch.Tensor):
        x = img
    else:
        raise TypeError(f"img must be numpy array or torch tensor, got {type(img)}")

    if x.ndim == 2:  # HW
        x = x[None, None, ...]  # 1,1,H,W
    elif x.ndim == 3:
        # HWC if last dim looks like channels; else CHW
        if (x.shape[-1] >= 1 and x.shape[-1] <= 4096) and (x.shape[0] > 8 and x.shape[1] > 8):
            x = x.permute(2, 0, 1)[None, ...]  # 1,C,H,W
        else:
            x = x[None, ...]  # 1,C,H,W
    elif x.ndim == 4:
        # BHWC if last dim looks like channels and middle dims are H,W
        if (x.shape[-1] >= 1 and x.shape[-1] <= 4096) and (x.shape[1] > 8 and x.shape[2] > 8):
            x = x.permute(0, 3, 1, 2)  # B,C,H,W
        # else already BCHW
    else:
        raise ValueError(f"Unsupported img ndim={x.ndim}")

    return x.to(device, non_blocking=True)


def _resize_cuda(
    y: torch.Tensor,
    out_hw: Tuple[int, int],
    mode: Literal["nearest", "bilinear"] = "bilinear",
    antialias: bool = True,
    chunk_c: int = 8,
) -> torch.Tensor:
    """
    Resize BCHW tensor. Optionally chunks channels on CUDA to reduce peak memory.
    """
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    B, C, H, W = y.shape
    if (out_h == H) and (out_w == W):
        return y

    def _interp(t: torch.Tensor) -> torch.Tensor:
        t = t.contiguous()
        if mode == "nearest":
            return F.interpolate(t, size=(out_h, out_w), mode="nearest")
        # bilinear
        if antialias:
            try:
                return F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False, antialias=True)
            except (TypeError, RuntimeError):
                # Some backends/dtypes (e.g., CPU fp16) may not support antialias.
                return F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
        return F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)

    if (not y.is_cuda) or (C <= chunk_c):
        return _interp(y)

    ys = []
    for s in range(0, C, chunk_c):
        ys.append(_interp(y[:, s:s + chunk_c, :, :]))
    return torch.cat(ys, dim=1)


# ----------------------------
# Cached binomial weights
# ----------------------------
_BINOM_CACHE: Dict[Tuple[int, int, str, Optional[int], torch.dtype], Tuple[torch.Tensor, torch.Tensor, int]] = {}


def _get_binom_weights(C: int, k: int, device: torch.device, dtype: torch.dtype):
    key = (C, k, device.type, device.index, dtype)
    if key in _BINOM_CACHE:
        return _BINOM_CACHE[key]
    if k == 3:
        coeffs = torch.tensor([1.0, 2.0, 1.0], device=device, dtype=dtype)
    elif k == 5:
        coeffs = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported k={k} (use 3 or 5)")
    coeffs = coeffs / coeffs.sum()
    pad = k // 2
    wv = coeffs.view(1, 1, k, 1).repeat(C, 1, 1, 1)  # (C,1,k,1)
    wh = coeffs.view(1, 1, 1, k).repeat(C, 1, 1, 1)  # (C,1,1,k)
    _BINOM_CACHE[key] = (wv, wh, pad)
    return wv, wh, pad


def binomial_blur_2d_cuda(x: torch.Tensor, k: int = 5, passes: int = 1) -> torch.Tensor:
    """
    BCHW depthwise separable binomial blur.
    """
    if passes <= 0:
        return x
    if x.ndim != 4:
        raise ValueError(f"Expected BCHW, got {tuple(x.shape)}")
    B, C, H, W = x.shape
    wv, wh, pad = _get_binom_weights(C, k, x.device, x.dtype)
    y = x
    for _ in range(int(passes)):
        y = F.conv2d(y, wv, padding=(pad, 0), groups=C)
        y = F.conv2d(y, wh, padding=(0, pad), groups=C)
    return y


def downsample_binomial_aa_2d_cuda(
    x: torch.Tensor,
    out_hw: Tuple[int, int],
    k: int = 5,
    passes: int = 1,
    all_nearest: bool = False,
) -> torch.Tensor:
    """
    Downsample BCHW.

    - default: blur + bilinear antialias resize (good spectral behavior)
    - all_nearest=True: nearest-neighbor downsample (fast, but aliases)
    """
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
    if out_h >= in_h and out_w >= in_w:
        return x

    if all_nearest:
        return _resize_cuda(x, (out_h, out_w), mode="nearest", antialias=False)

    y = binomial_blur_2d_cuda(x, k=k, passes=passes)
    return _resize_cuda(y, (out_h, out_w), mode="bilinear", antialias=True)


# ----------------------------
# Entropy: sample-only quantization + bincount
# ----------------------------
@torch.no_grad()
def compute_entropy_cuda_u8like(
    img_bchw: torch.Tensor,
    clip: int = 255,
    max_samples_per_channel: Optional[int] = 500_000,
    eps: float = 1e-12,
) -> float:
    """
    Empirical per-channel entropy for values expected to be in [0, clip] after rounding.
    """
    if img_bchw.ndim != 4:
        raise ValueError(f"Expected BCHW, got {tuple(img_bchw.shape)}")

    x = img_bchw
    B, C, H, W = x.shape
    N = int(B * H * W)

    if not x.is_floating_point():
        x = x.to(torch.float16 if x.is_cuda else torch.float32)

    entropy = 0.0
    for c in range(C):
        bins = x[:, c].reshape(-1)

        if (max_samples_per_channel is not None) and (N > int(max_samples_per_channel)):
            stride = int(math.ceil(N / float(max_samples_per_channel)))
            bins = bins[::stride]

        q = bins.round().clamp(0, float(clip)).to(torch.int64)
        counts = torch.bincount(q, minlength=int(clip) + 1).to(torch.float32)
        counts = counts[counts > 0]
        if counts.numel() == 0:
            continue
        probs = counts / counts.sum()
        entropy += float((-(probs * torch.log2(probs + eps)).sum()).item())
    return entropy


@torch.no_grad()
def compute_entropy_cuda_signed(
    img_bchw: torch.Tensor,
    clip: int = 255,
    max_samples_per_channel: Optional[int] = 500_000,
    eps: float = 1e-12,
) -> float:
    """
    Empirical per-channel entropy for signed residual values expected (after rounding) in [-clip, clip].

    We quantize to integers and map to [0, 2*clip] by adding `clip` as an offset.
    """
    if img_bchw.ndim != 4:
        raise ValueError(f"Expected BCHW, got {tuple(img_bchw.shape)}")

    x = img_bchw
    B, C, H, W = x.shape
    N = int(B * H * W)

    if not x.is_floating_point():
        x = x.to(torch.float16 if x.is_cuda else torch.float32)

    entropy = 0.0
    nbins = int(2 * clip + 1)
    offset = int(clip)

    for c in range(C):
        bins = x[:, c].reshape(-1)

        if (max_samples_per_channel is not None) and (N > int(max_samples_per_channel)):
            stride = int(math.ceil(N / float(max_samples_per_channel)))
            bins = bins[::stride]

        q = bins.round().clamp(-float(clip), float(clip)).to(torch.int64) + offset
        counts = torch.bincount(q, minlength=nbins).to(torch.float32)
        counts = counts[counts > 0]
        if counts.numel() == 0:
            continue
        probs = counts / counts.sum()
        entropy += float((-(probs * torch.log2(probs + eps)).sum()).item())
    return entropy


# ----------------------------
# Optional CPU pre-downscale for ultra-large inputs
# ----------------------------
def _maybe_cpu_pre_downscale_uint8(
    img: Union[np.ndarray, torch.Tensor],
    target_min_dim: int,
) -> Union[np.ndarray, torch.Tensor]:
    """
    If `img` is a CPU numpy/torch array and min(H,W) is huge, downscale it on CPU using INTER_AREA
    BEFORE moving to CUDA. This avoids a massive fp16 copy on GPU.
    """
    if cv2 is None:
        return img

    # Only do this for CPU-backed data.
    if isinstance(img, torch.Tensor):
        if img.device.type != "cpu":
            return img
        arr = img.detach()
        if arr.requires_grad:
            arr = arr.detach()
        try:
            np_img = arr.numpy()
        except Exception:
            return img
        out_type = "torch"
    else:
        np_img = img
        out_type = "numpy"

    if np_img.ndim < 2:
        return img

    # Determine H,W depending on layout
    if np_img.ndim == 2:
        H, W = np_img.shape
    elif np_img.ndim == 3:
        if np_img.shape[0] in (1, 3, 4) and np_img.shape[-1] not in (1, 3, 4):
            H, W = np_img.shape[1], np_img.shape[2]  # CHW
        else:
            H, W = np_img.shape[0], np_img.shape[1]  # HWC
    elif np_img.ndim == 4:
        np_img0 = np_img[0]
        resized0 = _maybe_cpu_pre_downscale_uint8(np_img0, target_min_dim)
        if out_type == "torch":
            return torch.from_numpy(resized0).to(img.dtype)
        return resized0
    else:
        return img

    if min(H, W) <= int(target_min_dim):
        return img

    scale = float(min(H, W)) / float(target_min_dim)
    new_h = max(1, int(round(H / scale)))
    new_w = max(1, int(round(W / scale)))

    if np_img.ndim == 2:
        resized = cv2.resize(np_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        if np_img.shape[0] in (1, 3, 4) and np_img.shape[-1] not in (1, 3, 4):
            chw = np_img
            hwc = np.transpose(chw, (1, 2, 0))
            hwc2 = cv2.resize(hwc, (new_w, new_h), interpolation=cv2.INTER_AREA)
            resized = np.transpose(hwc2, (2, 0, 1))
        else:
            resized = cv2.resize(np_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if out_type == "torch":
        return torch.from_numpy(resized).to(img.dtype)
    return resized


# ----------------------------
# Main: entropy-based grid schedule
# ----------------------------
@torch.no_grad()
def get_entropy_grid(
    img: Union[np.ndarray, torch.Tensor],
    num_levels: int = 16,
    res_min: int = 16,
    res_max: int = 25000,
    scale_step: float = 1.2,
    clip: int = 255,
    bw_order: int = 2,
    grid_dim: int = 2,
    hash_size: Optional[int] = None,
    hash_log2: Optional[int] = None,
    hash_weight_mode: Literal["efficiency", "marginal"] = "efficiency",
    max_samples_per_channel: Optional[int] = 500_000,
    pyramid_dtype: torch.dtype = torch.float16,
    return_details: bool = False,
    max_candidates: Optional[int] = None,
    # new knobs
    band_info_method: Literal["residual_entropy", "delta_entropy"] = "residual_entropy",
    all_nearest: bool = False,
    upsample_mode: Literal["nearest", "bilinear"] = "nearest",
    residual_clip: int = 255,
    # cost-aware discrete scheduling
    cost_budget: Optional[int] = None,
    max_return_res: Optional[int] = None,
    dp_iters: int = 32,
):
    """
    Returns:
      res_sel (np.ndarray[int64]): selected resolutions (length = num_levels)
      growth (np.ndarray[float]): per-step growth factors (length = num_levels-1)
      details (dict) if return_details=True

    band_info_method:
      - "residual_entropy": (requested) entropy(residual(high - up_nn(low))) * (res_high^grid_dim)
      - "delta_entropy":     (old) (H(level_k) - H(level_{k-1}))_+ * (res_k^grid_dim)

    all_nearest:
      - False (default): downsample uses binomial blur + bilinear antialias; upsample uses `upsample_mode`
      - True: downsample and upsample use nearest-neighbor

    cost_budget / max_return_res:
      - If cost_budget is not None, we treat each candidate resolution as having a trainable cost
        equal to the number of embedding-table entries (uniform hash assumption):
            cost(res) = min(hash_size, res^grid_dim)
        and solve a discrete min-max DP to make per-band information as equal as possible
        under the total cost budget.
      - max_return_res caps the largest selected resolution (after candidate generation).
    """
    if scale_step <= 1.0:
        raise ValueError(f"scale_step must be > 1, got {scale_step}")
    if num_levels < 2:
        raise ValueError("num_levels must be >= 2")

    # For ultra-large CPU inputs (e.g., gigapixel numpy / CPU tensor), do a CPU area resize first.
    img = _maybe_cpu_pre_downscale_uint8(img, target_min_dim=int(res_max))

    # Choose device (after CPU pre-downscale).
    if isinstance(img, torch.Tensor):
        device = img.device
        if device.type == "cpu" and torch.cuda.is_available():
            device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # CPU backend is more reliable in float32 for filtering/antialias.
    if device.type == "cpu" and pyramid_dtype == torch.float16:
        pyramid_dtype = torch.float32

    x = _to_bchw_torch(img, device=device)

    # If user accidentally passes a batch, keep only the first element (heuristic schedule).
    if x.shape[0] > 1:
        x = x[:1]

    # Ensure uint8 range early.
    if x.dtype != torch.uint8:
        x = x.clamp(0, 255).to(torch.uint8)

    _, C, H, W = x.shape
    min_dim = min(H, W)
    effective_res_max = int(min(res_max, min_dim))

    # One clamp resize if still above res_max (keeps memory bounded).
    if min_dim > effective_res_max:
        s0 = float(min_dim) / float(effective_res_max)
        new_h = max(1, int(round(H / s0)))
        new_w = max(1, int(round(W / s0)))
        xf = x.to(pyramid_dtype)
        if all_nearest:
            xf = _resize_cuda(xf, (new_h, new_w), mode="nearest", antialias=False)
        else:
            xf = _resize_cuda(xf, (new_h, new_w), mode="bilinear", antialias=True)
        x = torch.round(xf).clamp_(0, 255).to(torch.uint8)

    # Pyramid runs in float (filtering + resize).
    g_high = x.to(pyramid_dtype)

    # Blur control for default downsample.
    blur_passes = 0 if int(bw_order) <= 0 else (1 if int(bw_order) <= 2 else 2)
    blur_ksize = 5 if blur_passes > 0 else 3

    # Candidate lists
    candidate_res: list[float] = []
    candidate_band_info: list[float] = []

    # Convenience: upsample mode selection
    if all_nearest:
        up_mode = "nearest"
    else:
        up_mode = upsample_mode

    # Walk pyramid from high -> low; compute band info on the fly.
    Hh, Wh = int(g_high.shape[-2]), int(g_high.shape[-1])
    res_high = float(min(Hh, Wh))

    if max_candidates is None:
        max_candidates = max(int(4 * num_levels), int(num_levels + 8))

    # For delta-entropy method, we need entropies per level.
    entropies_levels: list[float] = []
    res_levels: list[float] = []

    # Optionally store detailed traces
    trace: Dict[str, Any] = {}

    while (res_high > float(res_min)) and (len(candidate_res) < int(max_candidates)):
        # Compute next level size.
        Hn = max(1, int(round(Hh / float(scale_step))))
        Wn = max(1, int(round(Wh / float(scale_step))))
        if Hn == Hh and Wn == Wh:
            break

        # Downsample to next (lower) level.
        g_low = downsample_binomial_aa_2d_cuda(
            g_high,
            out_hw=(Hn, Wn),
            k=blur_ksize,
            passes=blur_passes,
            all_nearest=all_nearest,
        )

        # Collect for delta-entropy if needed.
        if band_info_method == "delta_entropy":
            h_level = compute_entropy_cuda_u8like(g_high, clip=clip, max_samples_per_channel=max_samples_per_channel)
            entropies_levels.append(float(h_level))
            res_levels.append(float(res_high))

        # Residual-entropy band info (requested)
        if band_info_method == "residual_entropy":
            g_low_up = _resize_cuda(g_low, (Hh, Wh), mode=up_mode, antialias=False)
            residual = g_high - g_low_up
            h_res = compute_entropy_cuda_signed(
                residual,
                clip=int(residual_clip),
                max_samples_per_channel=max_samples_per_channel,
            )
            # Scale by number of grid keys at this level: N^d.
            band_info = float(h_res) * (float(res_high) ** float(grid_dim))
            candidate_res.append(float(res_high))
            candidate_band_info.append(float(band_info))

        # Advance
        g_high = g_low
        Hh, Wh = Hn, Wn
        res_high = float(min(Hh, Wh))

        if res_high <= 2.0:
            break

    # Add the coarsest "base" band (low frequencies). This matters for residual-entropy too.
    if band_info_method == "residual_entropy":
        h_base = compute_entropy_cuda_u8like(g_high, clip=clip, max_samples_per_channel=max_samples_per_channel)
        base_info = float(h_base) * (float(res_high) ** float(grid_dim))
        candidate_res.append(float(res_high))
        candidate_band_info.append(float(base_info))
    else:
        # Finish delta-entropy traces by adding last level entropy.
        h_last = compute_entropy_cuda_u8like(g_high, clip=clip, max_samples_per_channel=max_samples_per_channel)
        entropies_levels.append(float(h_last))
        res_levels.append(float(res_high))

        # Now convert level entropies -> marginal band info.
        # Sort increasing by resolution for consistent indexing.
        res_t = torch.tensor(res_levels, device=device, dtype=torch.float32)
        ent_t = torch.tensor(entropies_levels, device=device, dtype=torch.float32)
        perm = torch.argsort(res_t)
        res_t = res_t[perm]
        ent_t = ent_t[perm]

        delta = torch.zeros_like(ent_t)
        delta[0] = ent_t[0]
        if ent_t.numel() > 1:
            delta[1:] = (ent_t[1:] - ent_t[:-1]).clamp_min(0.0)
        band = delta * res_t.pow(float(grid_dim))

        candidate_res = res_t.detach().cpu().tolist()
        candidate_band_info = band.detach().cpu().tolist()

    # Convert candidates to tensors and sort by resolution (increasing).
    resolutions_t = torch.tensor(candidate_res, device=device, dtype=torch.float32)
    band_info_t = torch.tensor(candidate_band_info, device=device, dtype=torch.float32)

    perm = torch.argsort(resolutions_t)
    resolutions_t = resolutions_t[perm]
    band_info_t = band_info_t[perm]

    if resolutions_t.numel() == 0:
        max_r = float(res_min)
        res_out = np.geomspace(res_min, max_r, num_levels).astype(np.int64)
        res_out = np.maximum.accumulate(res_out)
        res_out = np.clip(res_out, int(res_min), int(max_r))
        growth = res_out[1:] / np.maximum(res_out[:-1], 1)
        if return_details:
            details = {
                "reason": "empty_candidates",
                "candidate_resolutions": [],
                "candidate_band_info": [],
                "max_return_res": max_return_res,
                "cost_budget": cost_budget,
            }
            return res_out, growth, details
        return res_out, growth

    # Hash collision weighting (optional)
    w_hash = None
    if hash_log2 is not None:
        hash_size = 1 << int(hash_log2)
    if hash_size is not None:
        w_hash = _hash_weight(
            resolutions_t=resolutions_t,
            hash_size=int(hash_size),
            grid_dim=int(grid_dim),
            mode=hash_weight_mode,
        )
        band_info_eff_t = band_info_t * w_hash
    else:
        band_info_eff_t = band_info_t

    # Cap the maximum returned resolution (post-candidate).
    if max_return_res is not None:
        cap_val = float(max_return_res)
        cap_idx = int(torch.searchsorted(resolutions_t, torch.tensor(cap_val, device=device), right=True).item()) - 1
        cap_idx = int(np.clip(cap_idx, 0, int(resolutions_t.numel()) - 1))
        resolutions_t = resolutions_t[: cap_idx + 1]
        band_info_t = band_info_t[: cap_idx + 1]
        band_info_eff_t = band_info_eff_t[: cap_idx + 1]
        if w_hash is not None:
            w_hash = w_hash[: cap_idx + 1]

    # If too few candidates (after optional cap): geometric fallback.
    if resolutions_t.numel() < int(num_levels):
        max_r = float(resolutions_t[-1].item())
        res_out = np.geomspace(res_min, max_r, num_levels).astype(np.int64)
        res_out = np.maximum.accumulate(res_out)
        res_out = np.clip(res_out, int(res_min), int(max_r))
        growth = res_out[1:] / np.maximum(res_out[:-1], 1)
        if return_details:
            details = {
                "reason": "candidates_too_shallow",
                "band_info_method": band_info_method,
                "all_nearest": all_nearest,
                "candidate_resolutions": resolutions_t.detach().cpu().numpy(),
                "candidate_band_info": band_info_t.detach().cpu().numpy(),
                "candidate_hash_weight": None if w_hash is None else w_hash.detach().cpu().numpy(),
                "candidate_band_info_effective": band_info_eff_t.detach().cpu().numpy(),
                "max_return_res": max_return_res,
                "cost_budget": cost_budget,
            }
            return res_out, growth, details
        return res_out, growth

    # Cost-aware discrete scheduling (min-max equalization under budget).
    if cost_budget is not None:
        cost_t = _level_cost_entries(resolutions_t, grid_dim=int(grid_dim), hash_size=hash_size)
        cost_np = cost_t.detach().cpu().numpy().astype(np.int64)
        info_np = band_info_eff_t.clamp_min(0.0).detach().cpu().numpy().astype(np.float64)
        M = int(resolutions_t.numel())
        L = int(num_levels)

        best_idx = None
        best_t = float("inf")
        best_cost = 0
        best_end = -1

        # Scan to maximize the largest resolution within budget.
        for end_idx in range(M - 1, L - 2, -1):
            # Quick necessary check (ignoring segment constraints).
            min_cost = int(cost_np[0] + cost_np[end_idx])
            if L > 2:
                min_cost += int(np.sum(cost_np[1 : (L - 1)]))
            if min_cost > int(cost_budget):
                continue

            idx_sol, t_sol, c_sol = _dp_minmax_equalize_info_with_budget(
                band_info=info_np,
                cost=cost_np,
                num_levels=L,
                end_idx=int(end_idx),
                budget=int(cost_budget),
                dp_iters=int(dp_iters),
            )
            if idx_sol is None:
                continue

            best_idx = idx_sol
            best_t = float(t_sol)
            best_cost = int(c_sol)
            best_end = int(end_idx)
            break  # first feasible is the largest end_idx

        if best_idx is not None:
            res_sel = (
                resolutions_t[torch.from_numpy(best_idx).to(resolutions_t.device)]
                .round()
                .to(torch.int64)
                .detach()
                .cpu()
                .numpy()
            )
            res_sel = np.clip(res_sel, int(res_min), int(resolutions_t[best_end].item()))
            growth = res_sel[1:] / np.maximum(res_sel[:-1], 1)
            if return_details:
                details = {
                    "reason": "ok_cost_aware",
                    "band_info_method": band_info_method,
                    "all_nearest": all_nearest,
                    "upsample_mode": up_mode,
                    "max_return_res": max_return_res,
                    "cost_budget": int(cost_budget),
                    "dp_iters": int(dp_iters),
                    "dp_t_best": float(best_t),
                    "total_cost": int(best_cost),
                    "candidate_resolutions": resolutions_t.detach().cpu().numpy(),
                    "candidate_band_info": band_info_t.detach().cpu().numpy(),
                    "candidate_hash_weight": None if w_hash is None else w_hash.detach().cpu().numpy(),
                    "candidate_band_info_effective": band_info_eff_t.detach().cpu().numpy(),
                    "candidate_cost_entries": cost_t.detach().cpu().numpy(),
                    "selected_indices": best_idx,
                    "selected_resolutions": res_sel,
                }
                return res_sel, growth, details
            return res_sel, growth

        # Infeasible budget: fall back to unconstrained selection, but surface diagnostics.
        min_req = None
        if M >= L:
            end_idx = L - 1
            min_req = int(cost_np[0] + cost_np[end_idx])
            if L > 2:
                min_req += int(np.sum(cost_np[1 : (L - 1)]))
        trace["cost_budget_infeasible"] = True
        trace["cost_budget"] = int(cost_budget)
        trace["min_required_cost"] = None if min_req is None else int(min_req)
        trace["max_return_res"] = max_return_res

    # Equalize cumulative effective band info to pick indices.
    cum = torch.cumsum(band_info_eff_t.clamp_min(0.0), dim=0)
    total = float(cum[-1].item())

    if total <= 0.0 or (not math.isfinite(total)):
        max_r = float(resolutions_t[-1].item())
        res_out = np.geomspace(res_min, max_r, num_levels).astype(np.int64)
        res_out = np.maximum.accumulate(res_out)
        for i in range(1, len(res_out)):
            if res_out[i] <= res_out[i - 1]:
                res_out[i] = res_out[i - 1] + 1
        res_out = np.clip(res_out, int(res_min), int(max_r))
        growth = res_out[1:] / np.maximum(res_out[:-1], 1)
        if return_details:
            details = {
                "reason": "non_finite_total",
                "band_info_method": band_info_method,
                "all_nearest": all_nearest,
                "max_return_res": max_return_res,
                "cost_budget": cost_budget,
                "candidate_resolutions": resolutions_t.detach().cpu().numpy(),
                "candidate_band_info": band_info_t.detach().cpu().numpy(),
                "candidate_hash_weight": None if w_hash is None else w_hash.detach().cpu().numpy(),
                "candidate_band_info_effective": band_info_eff_t.detach().cpu().numpy(),
            }
            return res_out, growth, details
        return res_out, growth

    targets = torch.linspace(0.0, total, steps=num_levels, device=device)
    idx = torch.searchsorted(cum, targets).clamp(0, len(resolutions_t) - 1)

    # enforce strictly increasing indices (and adjust if out-of-range)
    idx_np = idx.detach().cpu().numpy().astype(np.int64)
    M = int(resolutions_t.numel())
    idx_np = np.clip(idx_np, 0, M - 1)
    idx_np = np.maximum.accumulate(idx_np)

    if M >= int(num_levels):
        for i in range(1, len(idx_np)):
            if idx_np[i] <= idx_np[i - 1]:
                idx_np[i] = idx_np[i - 1] + 1
        if idx_np[-1] > M - 1:
            idx_np[-1] = M - 1
            for i in range(len(idx_np) - 2, -1, -1):
                idx_np[i] = min(idx_np[i], idx_np[i + 1] - 1)
            idx_np = np.clip(idx_np, 0, M - 1)

    res_sel = (
        resolutions_t[torch.from_numpy(idx_np).to(resolutions_t.device)]
        .round()
        .to(torch.int64)
        .detach()
        .cpu()
        .numpy()
    )
    res_sel = np.clip(res_sel, int(res_min), int(resolutions_t[-1].item()))
    growth = res_sel[1:] / np.maximum(res_sel[:-1], 1)

    if return_details:
        details = {
            "reason": "ok",
            "band_info_method": band_info_method,
            "all_nearest": all_nearest,
            "upsample_mode": up_mode,
            "max_return_res": max_return_res,
            "cost_budget": cost_budget,
            "candidate_resolutions": resolutions_t.detach().cpu().numpy(),
            "candidate_band_info": band_info_t.detach().cpu().numpy(),
            "candidate_hash_weight": None if w_hash is None else w_hash.detach().cpu().numpy(),
            "candidate_band_info_effective": band_info_eff_t.detach().cpu().numpy(),
            "selected_indices": idx_np,
            "selected_resolutions": res_sel,
            "total_effective_band_info": total,
        }
        if isinstance(trace, dict) and len(trace) > 0:
            details["trace"] = trace
        return res_sel, growth, details

    return res_sel, growth
