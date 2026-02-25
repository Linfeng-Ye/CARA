import math
import torch
import numpy as np
import torch.nn.functional as F
from typing import Union, Optional, Literal
import cv2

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
    x = n / T # load factor {# grid nodes}/{hash table size}

    if mode == "efficiency":
        w = (1.0 - torch.exp(-x)) / (x + 1e-12)
    elif mode == "marginal":
        w = (grid_dim * n * torch.exp(-x))
        w = w / (w.max() + 1e-12)
    else:
        raise ValueError(f"Unknown mode={mode}")
    return w.clamp_min(min_weight)

import math
import torch
import numpy as np
import torch.nn.functional as F
from typing import Union, Optional, Literal

# ----------------------------
# Helpers: normalize shapes -> BCHW
# ----------------------------


def _resize_down_chunked_cuda(
    y: torch.Tensor,
    out_hw: tuple[int, int],
    chunk_c: int = 8,
) -> torch.Tensor:
    """
    Resize BCHW by chunking channels to avoid CUDA 'area' (adaptive_avg_pool2d) instability.
    Uses bilinear+antialias (safe) and concatenates chunks back.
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
        yc = y[:, s:s + chunk_c, :, :].contiguous()
        ys.append(_interp(yc))
    return torch.cat(ys, dim=1)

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

    # pick first batch if provided and you only want heuristic from one image
    if x.ndim == 2:          # HW
        x = x[None, None, ...]                 # 1,1,H,W
    elif x.ndim == 3:
        # HWC if last dim looks like channels; else CHW
        if x.shape[-1] >= 1 and x.shape[-1] <= 4096 and x.shape[0] > 8 and x.shape[1] > 8:
            # HWC
            x = x.permute(2, 0, 1)[None, ...]  # 1,C,H,W
        else:
            # CHW
            x = x[None, ...]                   # 1,C,H,W
    elif x.ndim == 4:
        # BHWC if last dim looks like channels and middle dims are H,W
        if x.shape[-1] >= 1 and x.shape[-1] <= 4096 and x.shape[1] > 8 and x.shape[2] > 8:
            x = x.permute(0, 3, 1, 2)          # B,C,H,W
        # else already BCHW
    else:
        raise ValueError(f"Unsupported img ndim={x.ndim}")

    return x.to(device, non_blocking=True)

# ----------------------------
# Cached binomial weights (avoid re-alloc every level)
# ----------------------------
_BINOM_CACHE = {}
def _get_binom_weights(C: int, k: int, device, dtype):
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
    BCHW depthwise separable binomial blur. Runs on CPU or CUDA depending on x.device.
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
    out_hw: tuple[int, int],
    k: int = 5,
    passes: int = 1,
) -> torch.Tensor:
    """
    Blur + area downsample on GPU. Requires floating point.
    """
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    in_h, in_w = int(x.shape[-2]), int(x.shape[-1])
    if out_h >= in_h and out_w >= in_w:
        return x
    y = binomial_blur_2d_cuda(x, k=k, passes=passes)
    # return F.interpolate(y, size=(out_h, out_w), mode="area")
    return _resize_down_chunked_cuda(y, (out_h, out_w), chunk_c=8)

# ----------------------------
# GPU entropy (optional sampling cap)
# ----------------------------
@torch.no_grad()
def compute_entropy_cuda(
    img_bchw: torch.Tensor,
    clip: int = 255,
    max_samples_per_channel: Optional[int] = 6400000000,  # cap work on large levels
    eps: float = 1e-12,
) -> float:
    """
    Empirical per-channel entropy on CUDA using bincount.
    Works well once the pyramid is clamped to ~<= 5k.
    """
    if img_bchw.ndim != 4:
        raise ValueError(f"Expected BCHW, got {tuple(img_bchw.shape)}")

    x = img_bchw
    if not x.is_floating_point():
        x = x.to(torch.float16 if x.is_cuda else torch.float32)
    # quantize to 0..clip as uint8
    xq = torch.round(x).clamp_(0, float(clip)).to(torch.uint8)

    B, C, H, W = xq.shape
    N = B * H * W

    entropy = 0.0
    for c in range(C):
        bins = xq[:, c].reshape(-1)
        if (max_samples_per_channel is not None) and (N > max_samples_per_channel):
            # uniform subsample indices (GPU)
            idx = torch.randint(0, N, (max_samples_per_channel,), device=bins.device)
            bins = bins[idx]
        
        counts = torch.histc(bins.float(), bins=clip + 1, min=0, max=clip)
        # counts = torch.bincount(bins.to(torch.int64), minlength=int(clip) + 1)
        counts = counts[counts > 0]
       
        if counts.numel() == 0:
            continue
        probs = counts.to(torch.float32) / counts.sum()
        h = (-probs * torch.log2(probs + eps)).sum()
        entropy += float(h.item())/C
    breakpoint()
    
    return entropy


@torch.no_grad()
def get_entropy_grid(
    img: Union[np.ndarray, torch.Tensor],
    num_levels: int = 16,
    res_min: int = 16,
    res_max: int = 25000,
    scale_step: float = 1.05,
    clip: int = 255,
    bw_order: int = 2,  # kept: maps to blur passes
    grid_dim: int = 2,
    # hash-aware knobs (keep same signature)
    hash_size: Optional[int] = None,
    hash_log2: Optional[int] = None,
    hash_weight_mode: Literal["efficiency", "marginal"] = "efficiency",
    # speed knob
    max_samples_per_channel: Optional[int] = 6400000000,
    # dtype knob for the pyramid math
    pyramid_dtype: torch.dtype = torch.float16,
    return_details: bool = False,
    # pad: bool = False
):
    if scale_step <= 1.0:
        raise ValueError(f"scale_step must be > 1, got {scale_step}")

    # Choose device: stay where the tensor already is; otherwise use CUDA if available.
    if isinstance(img, torch.Tensor):
        device = img.device
        if device.type == "cpu" and torch.cuda.is_available():
            device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = _to_bchw_torch(img, device=device)

    # Ensure uint8-like range without materializing huge float32 copies if possible
    if x.dtype != torch.uint8:
        x = x.clamp(0, 255).to(torch.uint8)

    B, C, H, W = x.shape
    min_dim = min(H, W)
    max_dim = max(H, W)
    effective_res_max = int(min(res_max, min_dim))

    # Stage 0: clamp gigapixel -> <= res_max using CUDA "area" (supports any channel count)
    # NOTE: interpolate("area") needs float; use fp16 to reduce peak memory.
    if min_dim > effective_res_max:
        s0 = float(min_dim) / float(effective_res_max)
        new_h = max(1, int(round(H / s0)))
        new_w = max(1, int(round(W / s0)))
        
        x_f = x.to(pyramid_dtype)  # fp16 on cuda keeps peak memory down
        x_f = F.interpolate(x_f, size=(new_h, new_w), mode="area")
        x = torch.round(x_f).clamp_(0, 255).to(torch.uint8)

    # Now run the pyramid on reduced tensors (fast + stable)
    g = x.to(pyramid_dtype)

    blur_passes = 1 if int(bw_order) <= 2 else 2
    blur_ksize = 5

    information: list[float] = []
    resolutions: list[float] = []
    entropies: list[float] = []

    Hc, Wc = int(g.shape[-2]), int(g.shape[-1])
    res_eff = float(min(Hc, Wc))

    h0 = compute_entropy_cuda(g, clip=clip, max_samples_per_channel=max_samples_per_channel)
    information.append(float(h0) * (res_eff ** grid_dim))  # absolute (low-pass) surrogate at this scale
    resolutions.append(res_eff)
    entropies.append(float(h0))

    while res_eff > float(res_min):
        # print(res_eff, flush= True)
        Hn = max(1, int(round(Hc / float(scale_step))))
        Wn = max(1, int(round(Wc / float(scale_step))))
        if Hn == Hc and Wn == Wc:
            break

        g = downsample_binomial_aa_2d_cuda(g, out_hw=(Hn, Wn), k=blur_ksize, passes=blur_passes)
        Hc, Wc = Hn, Wn
        res_eff = float(min(Hc, Wc))

        hk = compute_entropy_cuda(g, clip=clip, max_samples_per_channel=max_samples_per_channel)
        information.append(float(hk) * (res_eff ** grid_dim))  # absolute (low-pass) surrogate at this scale
        resolutions.append(res_eff)
        entropies.append(float(hk))

        if res_eff <= 2.0:
            break

    information_t = torch.tensor(information, device=device, dtype=torch.float32)
    entropies_t = torch.tensor(entropies, device=device, dtype=torch.float32)
    resolutions_t = torch.tensor(resolutions, device=device, dtype=torch.float32)

    # sort by resolution (increasing)
    perm = torch.argsort(resolutions_t)
    resolutions_t = resolutions_t[perm]
    information_t = information_t[perm]
    entropies_t = entropies_t[perm]

    if entropies_t.numel() == 0:
        max_r = float(res_min)
        res_out = np.geomspace(res_min, max_r, num_levels).astype(np.int64)
        res_out = np.maximum.accumulate(res_out)
        res_out = np.clip(res_out, int(res_min), int(max_r))
        growth = res_out[1:] / np.maximum(res_out[:-1], 1)
        if return_details:
            details = {
                "reason": "empty_pyramid",
                "candidate_resolutions": [],
                "candidate_entropies": [],
            }
            return res_out, growth, information, resolutions, details
        return res_out, growth

    delta_entropy_t = torch.zeros_like(entropies_t)
    delta_entropy_t[0] = entropies_t[0]
    if entropies_t.numel() > 1:
        delta_entropy_t[1:] = (entropies_t[1:] - entropies_t[:-1]).clamp_min(0.0)

    band_info_t = delta_entropy_t * resolutions_t.pow(float(grid_dim))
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

    # If the pyramid is too shallow for the requested number of levels,
    # fall back to a geometric schedule over [res_min, res_max_candidate].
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
            return res_out, growth, information, resolutions, details
        return res_out, growth

    cum = torch.cumsum(band_info_eff_t.clamp_min(0.0), dim=0)
    total = float(cum[-1].item())
    if total <= 0.0 or not math.isfinite(total):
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
            return res_out, growth, information, resolutions, details
        return res_out, growth

    targets = torch.linspace(0.0, total, steps=num_levels, device=device)
    idx = torch.searchsorted(cum, targets).clamp(0, len(resolutions_t) - 1)

    # Convert to numpy indices and enforce a strictly increasing schedule *over candidate scales*,
    # without inventing intermediate resolutions (which would break the equal-quantile mapping).
    idx_np = idx.detach().cpu().numpy().astype(np.int64)
    M = int(resolutions_t.numel())
    idx_np = np.clip(idx_np, 0, M - 1)
    idx_np = np.maximum.accumulate(idx_np)

    if M >= int(num_levels):
        # push forward to make indices strictly increasing
        for i in range(1, len(idx_np)):
            if idx_np[i] <= idx_np[i - 1]:
                idx_np[i] = idx_np[i - 1] + 1
        # if we overflowed, pull back from the end
        if idx_np[-1] > M - 1:
            idx_np[-1] = M - 1
            for i in range(len(idx_np) - 2, -1, -1):
                idx_np[i] = min(idx_np[i], idx_np[i + 1] - 1)
            idx_np = np.clip(idx_np, 0, M - 1)

    res_sel = resolutions_t[torch.from_numpy(idx_np).to(resolutions_t.device)].round().to(torch.int64).detach().cpu().numpy()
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
        return res_sel, growth, information, resolutions, details
    return res_sel, growth
