"""
Resizeentropy_safe_bandinfo_optimized.py

Key changes vs the original:
  1) Avoid materializing full quantized copies (xq) for entropy: quantize ONLY the sampled pixels.
  2) Replace torch.histc() with torch.bincount() (no float bins / less overhead).
  3) Use cheap strided subsampling instead of torch.randint() to avoid index generation + gather.
  4) Optional CPU pre-downscale (cv2.INTER_AREA) for ultra-large CPU/numpy inputs BEFORE moving to CUDA.
  5) Remove unused intermediates (information_t / max_dim) and gate debug lists behind return_details.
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
    T = float(hash_size)
    N = resolutions_t.clamp_min(1.0)
    n = N.pow(float(grid_dim))  # n ~ N^d number of distinct grid keys
    x = n / T  # load factor (# grid nodes)/(hash table size)

    if mode == "efficiency":
        w = (1.0 - torch.exp(-x)) / (x + 1e-12)
    elif mode == "marginal":
        w = (grid_dim * n * torch.exp(-x))
        w = w / (w.max() + 1e-12)
    else:
        raise ValueError(f"Unknown mode={mode}")

    return w.clamp_min(min_weight)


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


def _resize_down_chunked_cuda(y: torch.Tensor, out_hw: Tuple[int, int], chunk_c: int = 8) -> torch.Tensor:
    """
    Resize BCHW by chunking channels when needed.
    Uses bilinear + antialias (safe on CUDA).
    """
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    B, C, H, W = y.shape
    if (out_h == H) and (out_w == W):
        return y

    def _interp(t: torch.Tensor) -> torch.Tensor:
        t = t.contiguous()
        try:
            return F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False, antialias=True)
        except TypeError:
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
) -> torch.Tensor:
    """
    Blur + antialiased resize on GPU. Requires floating point.
    """
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
    if out_h >= in_h and out_w >= in_w:
        return x
    y = binomial_blur_2d_cuda(x, k=k, passes=passes)
    return _resize_down_chunked_cuda(y, (out_h, out_w), chunk_c=8)


# ----------------------------
# Entropy: sample-only quantization + bincount
# ----------------------------
@torch.no_grad()
def compute_entropy_cuda(
    img_bchw: torch.Tensor,
    clip: int = 255,
    max_samples_per_channel: Optional[int] = 500_000_0000,
    eps: float = 1e-12,
) -> float:
    """
    Empirical per-channel entropy.

    Performance notes:
      - DOES NOT materialize a full uint8 quantized tensor.
      - Subsamples with a cheap stride (no torch.randint + gather).
      - Uses torch.bincount on int64 bins (no histc float bins).
    """
    if img_bchw.ndim != 4:
        raise ValueError(f"Expected BCHW, got {tuple(img_bchw.shape)}")

    x = img_bchw
    B, C, H, W = x.shape
    N = int(B * H * W)

    # Use float on GPU to support resize pipeline; but don't upcast unnecessarily.
    if not x.is_floating_point():
        x = x.to(torch.float16 if x.is_cuda else torch.float32)

    entropy = 0.0
    for c in range(C):
        bins = x[:, c].reshape(-1)

        # Cheap deterministic subsample if very large.
        if (max_samples_per_channel is not None) and (N > int(max_samples_per_channel)):
            stride = int(math.ceil(N / float(max_samples_per_channel)))
            bins = bins[::stride]

        # Quantize ONLY the sampled values.
        q = bins.round().clamp(0, float(clip)).to(torch.int64)
        counts = torch.bincount(q, minlength=int(clip) + 1).to(torch.float32)
        counts = counts[counts > 0]
        if counts.numel() == 0:
            continue
        probs = counts / counts.sum()
        h = -(probs * torch.log2(probs + eps)).sum()
        entropy += float(h.item())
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

    Returns the same container type (np.ndarray or torch.Tensor) as input.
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
        # zero-copy view if possible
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
        # CHW vs HWC
        if np_img.shape[0] in (1, 3, 4) and np_img.shape[-1] not in (1, 3, 4):
            # CHW
            H, W = np_img.shape[1], np_img.shape[2]
        else:
            # HWC
            H, W = np_img.shape[0], np_img.shape[1]
    elif np_img.ndim == 4:
        # treat as BCHW/BHWC; resize only the first element
        # (entropy grid is a heuristic; doing all B can be extremely expensive)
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

    # Perform resize depending on layout
    if np_img.ndim == 2:
        resized = cv2.resize(np_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        if np_img.shape[0] in (1, 3, 4) and np_img.shape[-1] not in (1, 3, 4):
            # CHW -> HWC, resize, back to CHW
            chw = np_img
            hwc = np.transpose(chw, (1, 2, 0))
            hwc2 = cv2.resize(hwc, (new_w, new_h), interpolation=cv2.INTER_AREA)
            resized = np.transpose(hwc2, (2, 0, 1))
        else:
            # HWC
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
    # speed knob: bound candidate scales so you don't build a 40+ level pyramid unnecessarily
    max_candidates: Optional[int] = None,
):
    if scale_step <= 1.0:
        raise ValueError(f"scale_step must be > 1, got {scale_step}")

    # For ultra-large CPU inputs (e.g., gigapixel numpy / CPU tensor), do a CPU area resize first.
    # This is the single biggest win for peak memory + runtime in the gigapixel regime.
    img = _maybe_cpu_pre_downscale_uint8(img, target_min_dim=int(res_max))

    # Choose device (after CPU pre-downscale).
    if isinstance(img, torch.Tensor):
        device = img.device
        if device.type == "cpu" and torch.cuda.is_available():
            device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    # If we are still above res_max and the tensor is already on CUDA,
    # do ONE clamp resize (but note: this will still allocate a float copy of x on GPU).
    if min_dim > effective_res_max:
        s0 = float(min_dim) / float(effective_res_max)
        new_h = max(1, int(round(H / s0)))
        new_w = max(1, int(round(W / s0)))

        x_f = x.to(pyramid_dtype)
        # Use bilinear+antialias for stability; mode="area" is fastest but has been crashy in some builds.
        try:
            x_f = F.interpolate(x_f, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
        except TypeError:
            x_f = F.interpolate(x_f, size=(new_h, new_w), mode="bilinear", align_corners=False)
        x = torch.round(x_f).clamp_(0, 255).to(torch.uint8)

    # Pyramid runs in float (for filtering + resize).
    g = x.to(pyramid_dtype)

    # Blur control: bw_order<=0 disables the explicit binomial blur (relies on antialias in resize).
    blur_passes = 0 if int(bw_order) <= 0 else (1 if int(bw_order) <= 2 else 2)
    blur_ksize = 5 if blur_passes > 0 else 3

    entropies: list[float] = []
    resolutions: list[float] = []

    if max_candidates is None:
        max_candidates = max(int(4 * num_levels), int(num_levels + 8))

    Hc, Wc = int(g.shape[-2]), int(g.shape[-1])
    res_eff = float(min(Hc, Wc))

    h0 = compute_entropy_cuda(g, clip=clip, max_samples_per_channel=max_samples_per_channel)
    entropies.append(float(h0))
    resolutions.append(res_eff)

    while (res_eff > float(res_min)) and (len(entropies) < int(max_candidates)):
        Hn = max(1, int(round(Hc / float(scale_step))))
        Wn = max(1, int(round(Wc / float(scale_step))))
        if Hn == Hc and Wn == Wc:
            break

        g = downsample_binomial_aa_2d_cuda(g, out_hw=(Hn, Wn), k=blur_ksize, passes=blur_passes)
        Hc, Wc = Hn, Wn
        res_eff = float(min(Hc, Wc))

        hk = compute_entropy_cuda(g, clip=clip, max_samples_per_channel=max_samples_per_channel)
        entropies.append(float(hk))
        resolutions.append(res_eff)

        if res_eff <= 2.0:
            break

    entropies_t = torch.tensor(entropies, device=device, dtype=torch.float32)
    resolutions_t = torch.tensor(resolutions, device=device, dtype=torch.float32)

    # sort by resolution (increasing)
    perm = torch.argsort(resolutions_t)
    resolutions_t = resolutions_t[perm]
    entropies_t = entropies_t[perm]

    if entropies_t.numel() == 0:
        max_r = float(res_min)
        res_out = np.geomspace(res_min, max_r, num_levels).astype(np.int64)
        res_out = np.maximum.accumulate(res_out)
        res_out = np.clip(res_out, int(res_min), int(max_r))
        growth = res_out[1:] / np.maximum(res_out[:-1], 1)
        if return_details:
            details = {"reason": "empty_pyramid", "candidate_resolutions": [], "candidate_entropies": []}
            return res_out, growth, details
        return res_out, growth

    # Marginal band information: ΔH_k · N_k^d
    delta_entropy_t = torch.zeros_like(entropies_t)
    delta_entropy_t[0] = entropies_t[0]
    if entropies_t.numel() > 1:
        delta_entropy_t[1:] = (entropies_t[1:] - entropies_t[:-1]).clamp_min(0.0)

    band_info_t = delta_entropy_t * resolutions_t.pow(float(grid_dim))
    breakpoint()
    # hash collision weighting (optional; applied to marginal band information)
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

    # If pyramid is too shallow for num_levels: geometric fallback.
    if resolutions_t.numel() < int(num_levels):
        max_r = float(resolutions_t[-1].item())
        res_out = np.geomspace(res_min, max_r, num_levels).astype(np.int64)
        res_out = np.maximum.accumulate(res_out)
        res_out = np.clip(res_out, int(res_min), int(max_r))
        growth = res_out[1:] / np.maximum(res_out[:-1], 1)
        if return_details:
            details = {
                "reason": "pyramid_too_shallow",
                "candidate_resolutions": resolutions_t.detach().cpu().numpy(),
                "candidate_entropies": entropies_t.detach().cpu().numpy(),
                "candidate_delta_entropy": delta_entropy_t.detach().cpu().numpy(),
                "candidate_band_info": band_info_t.detach().cpu().numpy(),
                "candidate_hash_weight": None if w_hash is None else w_hash.detach().cpu().numpy(),
                "candidate_band_info_effective": band_info_eff_t.detach().cpu().numpy(),
            }
            return res_out, growth, details
        return res_out, growth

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
                "candidate_resolutions": resolutions_t.detach().cpu().numpy(),
                "candidate_entropies": entropies_t.detach().cpu().numpy(),
                "candidate_delta_entropy": delta_entropy_t.detach().cpu().numpy(),
                "candidate_band_info": band_info_t.detach().cpu().numpy(),
                "candidate_hash_weight": None if w_hash is None else w_hash.detach().cpu().numpy(),
                "candidate_band_info_effective": band_info_eff_t.detach().cpu().numpy(),
            }
            return res_out, growth, details
        return res_out, growth

    targets = torch.linspace(0.0, total, steps=num_levels, device=device)
    idx = torch.searchsorted(cum, targets).clamp(0, len(resolutions_t) - 1)

    # enforce a strictly increasing schedule over candidate indices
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
            "candidate_resolutions": resolutions_t.detach().cpu().numpy(),
            "candidate_entropies": entropies_t.detach().cpu().numpy(),
            "candidate_delta_entropy": delta_entropy_t.detach().cpu().numpy(),
            "candidate_band_info": band_info_t.detach().cpu().numpy(),
            "candidate_hash_weight": None if w_hash is None else w_hash.detach().cpu().numpy(),
            "candidate_band_info_effective": band_info_eff_t.detach().cpu().numpy(),
            "selected_indices": idx_np,
            "selected_resolutions": res_sel,
            "total_effective_band_info": total,
        }
        return res_sel, growth, details
    return res_sel, growth
