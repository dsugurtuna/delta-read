"""AeroPath training and model comparison. Run with python -m archive.training.aeropath."""

import argparse
import gc
import inspect
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.networks.nets import SwinUNETR, UNet
from scipy import ndimage
from torch import nn

from delta_read.reader import summarize
from delta_read.sampling import monte_carlo_benchmark, partition_z_slabs


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_distal_thin_mask(
    binary_mask: np.ndarray, erosion_iters: int = 1
) -> np.ndarray:
    m = binary_mask > 0.5
    return (
        np.zeros_like(m, dtype=bool)
        if not np.any(m)
        else (m & (~ndimage.binary_opening(m, iterations=erosion_iters)))
    )


def _dice_np(pred: np.ndarray, ref: np.ndarray) -> float:
    p, r = pred > 0.5, ref > 0.5
    d = int(np.sum(p)) + int(np.sum(r))
    return 1.0 if d == 0 else float(2.0 * np.sum(p & r) / d)


def _distal_recall_np(
    pred: np.ndarray, ref: np.ndarray, erosion_iters: int = 1
) -> float:
    dist = extract_distal_thin_mask(ref, erosion_iters)
    n = int(np.sum(dist))
    return 1.0 if n == 0 else float(np.sum((pred > 0.5) & dist) / n)


def build_slab_records(
    samples: list[Any],
    probs_a: list[np.ndarray],
    probs_b: list[np.ndarray],
    slab_slices: int = 8,
) -> list[dict[str, Any]]:
    recs, eps = [], 1e-6
    for s, pa, pb in zip(samples, probs_a, probs_b):
        ma, mb, y = (
            (pa > 0.5).astype(np.float32),
            (pb > 0.5).astype(np.float32),
            s.airway.astype(np.float32),
        )
        ent = -0.5 * (
            np.clip(pa, eps, 1 - eps) * np.log(np.clip(pa, eps, 1 - eps))
            + np.clip(1 - pa, eps, 1 - eps) * np.log(np.clip(1 - pa, eps, 1 - eps))
            + np.clip(pb, eps, 1 - eps) * np.log(np.clip(pb, eps, 1 - eps))
            + np.clip(1 - pb, eps, 1 - eps) * np.log(np.clip(1 - pb, eps, 1 - eps))
        )
        slabs = partition_z_slabs(y.shape[0], slab_slices)
        recs.append(
            {
                "patient_id": s.patient_id,
                "z_spans": [list(span) for span in slabs],
                "a": np.asarray(
                    [float(np.sum(ma[z0:z1])) * s.voxel_ml for z0, z1 in slabs],
                    dtype=np.float64,
                ),
                "b": np.asarray(
                    [float(np.sum(mb[z0:z1])) * s.voxel_ml for z0, z1 in slabs],
                    dtype=np.float64,
                ),
                "y": np.asarray(
                    [float(np.sum(y[z0:z1])) * s.voxel_ml for z0, z1 in slabs],
                    dtype=np.float64,
                ),
                "sym": np.asarray(
                    [
                        float(np.sum(np.abs(ma[z0:z1] - mb[z0:z1]))) * s.voxel_ml
                        for z0, z1 in slabs
                    ],
                    dtype=np.float64,
                ),
                "ent": np.asarray(
                    [float(np.mean(ent[z0:z1])) for z0, z1 in slabs], dtype=np.float64
                ),
            }
        )
    return recs


def build_resunet3d(dropout: float = 0.05) -> nn.Module:
    """4-level 3D ResUNet (16,32,64,128) + 1x1x1 head (~1.21M params)."""
    backbone = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=16,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
        norm="INSTANCE",
        act="PRELU",
        dropout=dropout,
    )
    head = nn.Conv3d(16, 2, kernel_size=1)
    with torch.no_grad():
        head.bias[0] = 2.0
        head.bias[1] = -2.0
    return nn.Sequential(backbone, head)


def load_swin_ssl_weights(model: nn.Module, path: Path) -> tuple[int, int]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if hasattr(model, "load_from"):
        try:
            model.load_from(
                weights=ckpt
                if (isinstance(ckpt, dict) and "state_dict" in ckpt)
                else {"state_dict": sd}
            )
            n = (
                len(model.swinViT.state_dict())
                if hasattr(model, "swinViT")
                else len(model.state_dict())
            )
            return n, n
        except (KeyError, RuntimeError, AttributeError, ValueError) as error:
            log(f"MONAI load_from failed. Trying explicit key mapping. {error}")
    msd, mapped = model.state_dict(), {}
    for raw_k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        k = raw_k
        for pfx in ("module.", "swinViT.", "encoder.", "backbone."):
            k = k.removeprefix(pfx)
        for cand in (
            raw_k,
            k,
            f"swinViT.{k}",
            f"swinViT.{k.replace('mlp.fc1', 'mlp.linear1').replace('mlp.fc2', 'mlp.linear2')}",
        ):
            if (
                cand.startswith("swinViT.")
                and cand in msd
                and msd[cand].shape == v.shape
            ):
                mapped[cand] = v
                break
    model.load_state_dict(mapped, strict=False)
    return len(mapped), len(model.swinViT.state_dict()) if hasattr(
        model, "swinViT"
    ) else len(msd)


def build_ssl_swin_unetr3d(
    feature_size: int = 48,
    img_size: tuple[int, int, int] = (128, 128, 128),
    use_checkpoint: bool = False,
    pretrained_path: Path | None = None,
) -> tuple[nn.Module, tuple[int, int]]:
    sig = inspect.signature(SwinUNETR.__init__)
    kw: dict[str, Any] = {
        "in_channels": 1,
        "out_channels": 2,
        "feature_size": feature_size,
        "use_checkpoint": use_checkpoint,
    }
    if "img_size" in sig.parameters:
        kw["img_size"] = img_size
    if "spatial_dims" in sig.parameters:
        kw["spatial_dims"] = 3
    m = SwinUNETR(**kw)
    info = (0, len(m.swinViT.state_dict()) if hasattr(m, "swinViT") else 0)
    if pretrained_path is not None:
        info = load_swin_ssl_weights(m, pretrained_path)
    return m, info


class MaskedSlabDiceBCELoss(nn.Module):
    """Binary BCEWithLogits + batch-pooled Soft Dice strictly on annotated 3D slabs."""

    def __init__(
        self, error_weight: float = 1.0, pos_weight: float = 1.0, smooth: float = 1e-3
    ) -> None:
        super().__init__()
        self.error_weight = float(error_weight)
        self.pos_weight = float(pos_weight)
        self.smooth = float(smooth)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        slab_mask: torch.Tensor,
        prior_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_fg = logits[:, 1:2].float() - logits[:, 0:1].float()
        probs = torch.sigmoid(z_fg)
        t, m = target.float(), slab_mask.float()
        if prior_prob is not None and self.error_weight > 1.0:
            err = ((prior_prob.float() > 0.5).float() != (t > 0.5).float()).float()
            eff_w = m * (1.0 + (self.error_weight - 1.0) * err)
        else:
            eff_w = m
        pw = torch.tensor(self.pos_weight, device=z_fg.device, dtype=z_fg.dtype)
        bce = (
            F.binary_cross_entropy_with_logits(z_fg, t, pos_weight=pw, reduction="none")
            * eff_w
        ).sum() / eff_w.sum().clamp_min(1.0)
        inter = (eff_w * probs * t).sum()
        denom = (eff_w * (probs + t)).sum()
        dice = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 0.5 * dice + 0.5 * bce


@dataclass
class VolumeSample:
    patient_id: str
    ct: np.ndarray
    airway: np.ndarray
    lung: np.ndarray
    voxel_ml: float
    lung_vol_l: float


@dataclass
class DeviceSample:
    ct: torch.Tensor
    airway: torch.Tensor
    slab_mask: torch.Tensor
    fg_zyx: torch.Tensor
    bg_zyx: torch.Tensor


def _resample_sitk(img: Any, target_spacing: float, is_label: bool) -> Any:
    import SimpleITK as sitk

    img = sitk.DICOMOrient(img, "LPS")
    sp, sz = img.GetSpacing(), img.GetSize()
    new_sp = (target_spacing, target_spacing, target_spacing)
    new_sz = [max(1, round(sz[i] * (sp[i] / new_sp[i]))) for i in range(3)]
    r = sitk.ResampleImageFilter()
    r.SetOutputSpacing(new_sp)
    r.SetSize(new_sz)
    r.SetOutputDirection(img.GetDirection())
    r.SetOutputOrigin(img.GetOrigin())
    r.SetTransform(sitk.Transform())
    r.SetDefaultPixelValue(0 if is_label else -1024.0)
    r.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    return r.Execute(img)


def _pad_to_min_shape(arr: np.ndarray, min_shape: tuple[int, int, int]) -> np.ndarray:
    pads = [
        (max(0, req - cur) // 2, max(0, req - cur) - max(0, req - cur) // 2)
        for cur, req in zip(arr.shape, min_shape)
    ]
    return (
        arr
        if all(p == (0, 0) for p in pads)
        else np.pad(arr, pads, mode="constant", constant_values=0)
    )


def fill_lung_envelope(lung_mask: np.ndarray) -> np.ndarray:
    """Close and axially hole-fill a binary lung mask so carved intrapulmonary bronchial lumens are restored."""
    closed = ndimage.binary_closing(lung_mask > 0, iterations=2)
    filled = np.zeros_like(closed, dtype=bool)
    for z in range(closed.shape[0]):
        if np.any(closed[z]):
            filled[z] = ndimage.binary_fill_holes(closed[z])
    return filled.astype(np.uint8)


def load_aeropath_dataset(
    data_root: Path,
    target_spacing: float = 1.0,
    min_patch: tuple[int, int, int] = (128, 128, 128),
) -> list[VolumeSample]:
    import SimpleITK as sitk

    data_dir = data_root / "data"
    pdirs = sorted(
        [d for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    voxel_ml = (target_spacing**3) / 1000.0
    samples: list[VolumeSample] = []
    for idx, pdir in enumerate(pdirs, start=1):
        pid = pdir.name
        ct_p, air_p, lung_p = (
            pdir / f"{pid}_CT_HR.nii.gz",
            pdir / f"{pid}_CT_HR_label_airways.nii.gz",
            pdir / f"{pid}_CT_HR_label_lungs.nii.gz",
        )
        if not (ct_p.is_file() and air_p.is_file() and lung_p.is_file()):
            continue
        ct = sitk.GetArrayFromImage(
            _resample_sitk(sitk.ReadImage(str(ct_p)), target_spacing, False)
        ).astype(np.float32)
        air = (
            sitk.GetArrayFromImage(
                _resample_sitk(sitk.ReadImage(str(air_p)), target_spacing, True)
            )
            > 0
        ).astype(np.uint8)
        lung = (
            sitk.GetArrayFromImage(
                _resample_sitk(sitk.ReadImage(str(lung_p)), target_spacing, True)
            )
            > 0
        ).astype(np.uint8)
        d, h, w = (
            min(ct.shape[0], air.shape[0], lung.shape[0]),
            min(ct.shape[1], air.shape[1], lung.shape[1]),
            min(ct.shape[2], air.shape[2], lung.shape[2]),
        )
        ct, air, lung = ct[:d, :h, :w], air[:d, :h, :w], lung[:d, :h, :w]
        coords = np.argwhere((lung > 0) | (air > 0))
        z0, y0, x0 = np.maximum(coords.min(axis=0) - 10, 0)
        z1, y1, x1 = np.minimum(coords.max(axis=0) + 11, [d, h, w])
        ct, air, lung = (
            ct[z0:z1, y0:y1, x0:x1],
            air[z0:z1, y0:y1, x0:x1],
            lung[z0:z1, y0:y1, x0:x1],
        )
        # Full uncarved expert 3D bronchial tree (avoids carved-out airway lumens in label_lungs!)
        full_air = air.astype(np.uint8)
        lung_filled = fill_lung_envelope(lung)
        ct_norm = _pad_to_min_shape(
            np.clip((ct + 1024.0) / 1274.0, 0.0, 1.0).astype(np.float32), min_patch
        )
        full_air = _pad_to_min_shape(full_air, min_patch)
        lung_filled = _pad_to_min_shape(lung_filled, min_patch)
        lung_l = max(0.1, float(np.sum(lung_filled)) * voxel_ml / 1000.0)
        samples.append(
            VolumeSample(
                f"AeroPath_{pid}", ct_norm, full_air, lung_filled, voxel_ml, lung_l
            )
        )
        if idx % 9 == 0 or idx == len(pdirs):
            log(
                f"  Loaded {idx}/{len(pdirs)} HRCTs @ {target_spacing}mm (last={pid}, shape={ct_norm.shape}, airway={np.sum(full_air) * voxel_ml:.1f}mL, lung={lung_l:.2f}L)"
            )
    return samples


def build_sparse_slab_mask(
    shape: tuple[int, int, int],
    budget_fraction: float,
    slab_slices: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if budget_fraction >= 0.999:
        return np.ones(shape, dtype=np.uint8)
    slabs = partition_z_slabs(shape[0], slab_slices)
    bn = max(1, min(len(slabs), round(len(slabs) * budget_fraction)))
    sel = rng.choice(len(slabs), size=bn, replace=False)
    mask = np.zeros(shape, dtype=np.uint8)
    for k in sel:
        z0, z1 = slabs[int(k)]
        mask[z0:z1] = 1
    return mask


def stage_samples_on_device(
    samples: list[VolumeSample],
    slab_masks: list[np.ndarray],
    device: torch.device,
    max_bg: int = 200_000,
    seed: int = 42,
) -> list[DeviceSample]:
    """Stage training volumes and patch sampling coordinates on the selected device."""
    rng = np.random.default_rng(seed)
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    staged = []
    for s, sm in zip(samples, slab_masks):
        fg = np.argwhere((s.airway > 0) & (sm > 0)).astype(np.int32)
        bg_in = np.argwhere((s.lung > 0) & (s.airway == 0) & (sm > 0)).astype(np.int32)
        bg_out = np.argwhere((s.lung == 0) & (s.airway == 0) & (sm > 0)).astype(
            np.int32
        )
        m_in = int(0.7 * max_bg)
        m_out = max_bg - m_in
        if len(bg_in) > m_in:
            bg_in = bg_in[rng.choice(len(bg_in), size=m_in, replace=False)]
        if len(bg_out) > m_out:
            bg_out = bg_out[rng.choice(len(bg_out), size=m_out, replace=False)]
        if len(bg_in) > 0 and len(bg_out) > 0:
            bg = np.concatenate([bg_in, bg_out], axis=0)
        elif len(bg_in) > 0:
            bg = bg_in
        elif len(bg_out) > 0:
            bg = bg_out
        else:
            bg = np.argwhere((s.airway == 0) & (sm > 0)).astype(np.int32)
            if len(bg) > max_bg:
                bg = bg[rng.choice(len(bg), size=max_bg, replace=False)]
        staged.append(
            DeviceSample(
                ct=torch.from_numpy(s.ct).to(device, dtype=dt, non_blocking=True),
                airway=torch.from_numpy(s.airway).to(
                    device, dtype=torch.uint8, non_blocking=True
                ),
                slab_mask=torch.from_numpy(sm.astype(np.uint8)).to(
                    device, dtype=torch.uint8, non_blocking=True
                ),
                fg_zyx=torch.from_numpy(fg).to(
                    device, dtype=torch.int32, non_blocking=True
                ),
                bg_zyx=torch.from_numpy(bg).to(
                    device, dtype=torch.int32, non_blocking=True
                ),
            )
        )
    return staged


def sample_device_batch(
    staged: list[DeviceSample],
    xb: torch.Tensor,
    yb: torch.Tensor,
    sb: torch.Tensor,
    patch_size: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    bs, (pd, ph, pw), n_scans = xb.shape[0], patch_size, len(staged)
    for b in range(bs):
        ds = staged[int(rng.integers(0, n_scans))]
        d, h, w = ds.ct.shape
        n_fg, n_bg = ds.fg_zyx.shape[0], ds.bg_zyx.shape[0]
        if n_fg > 0 and rng.random() < 0.65:
            c = ds.fg_zyx[int(rng.integers(0, n_fg))]
            cz, cy, cx = int(c[0].item()), int(c[1].item()), int(c[2].item())
        elif n_bg > 0:
            c = ds.bg_zyx[int(rng.integers(0, n_bg))]
            cz, cy, cx = int(c[0].item()), int(c[1].item()), int(c[2].item())
        else:
            cz, cy, cx = d // 2, h // 2, w // 2
        z0 = max(
            0, min(d - pd, cz + int(rng.integers(-pd // 6, pd // 6 + 1)) - pd // 2)
        )
        y0 = max(
            0, min(h - ph, cy + int(rng.integers(-ph // 6, ph // 6 + 1)) - ph // 2)
        )
        x0 = max(
            0, min(w - pw, cx + int(rng.integers(-pw // 6, pw // 6 + 1)) - pw // 2)
        )
        xb[b, 0].copy_(ds.ct[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw])
        yb[b, 0].copy_(ds.airway[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw])
        sb[b, 0].copy_(ds.slab_mask[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw])
    dev = xb.device
    fw = torch.rand(bs, device=dev) < 0.5
    if bool(fw.any()):
        xb[fw], yb[fw], sb[fw] = xb[fw].flip(-1), yb[fw].flip(-1), sb[fw].flip(-1)
    fh = torch.rand(bs, device=dev) < 0.5
    if bool(fh.any()):
        xb[fh], yb[fh], sb[fh] = xb[fh].flip(-2), yb[fh].flip(-2), sb[fh].flip(-2)
    fj = torch.rand(bs, device=dev) < 0.4
    if bool(fj.any()):
        nj = int(fj.sum().item())
        sc = torch.empty((nj, 1, 1, 1, 1), device=dev, dtype=xb.dtype).uniform_(
            0.94, 1.06
        )
        sh = torch.empty((nj, 1, 1, 1, 1), device=dev, dtype=xb.dtype).uniform_(
            -0.02, 0.02
        )
        xb[fj] = (xb[fj] * sc + sh).clamp_(0.0, 1.0)


def autotune_batch_size(
    model: nn.Module,
    loss_fn: nn.Module,
    patch_size: tuple[int, int, int],
    device: torch.device,
    target_frac: float = 0.86,
    min_bs: int = 2,
    max_bs: int = 128,
) -> tuple[int, float, float]:
    """Measure exact marginal VRAM per 128^3 sample and scale batch_size to fill ~86% of 95GB VRAM."""
    if device.type != "cuda":
        return min_bs, 0.0, 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    free_b, _ = torch.cuda.mem_get_info(device)
    base_alloc = torch.cuda.memory_allocated(device)
    opt_b = 12 * sum(p.numel() for p in model.parameters() if p.requires_grad)

    xb = torch.zeros((2, 1, *patch_size), device=device, dtype=torch.bfloat16)
    yb = torch.zeros((2, 1, *patch_size), device=device, dtype=torch.float32)
    sb = torch.ones((2, 1, *patch_size), device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(xb), yb, sb)
    loss.backward()
    torch.cuda.synchronize(device)
    peak2 = torch.cuda.max_memory_allocated(device)
    del xb, yb, sb, loss
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    per_sample = max(1.0, (peak2 - base_alloc) / 2.0)
    cand_bs = max(
        min_bs,
        min(
            max_bs,
            (
                int(
                    max(per_sample * min_bs, free_b * target_frac - opt_b) // per_sample
                )
                // 2
            )
            * 2,
        ),
    )
    alloc_gb, res_gb = 0.0, 0.0
    while cand_bs >= min_bs:
        try:
            torch.cuda.reset_peak_memory_stats(device)
            xb = torch.zeros(
                (cand_bs, 1, *patch_size), device=device, dtype=torch.bfloat16
            )
            yb = torch.zeros(
                (cand_bs, 1, *patch_size), device=device, dtype=torch.float32
            )
            sb = torch.ones(
                (cand_bs, 1, *patch_size), device=device, dtype=torch.float32
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(xb), yb, sb)
            loss.backward()
            torch.cuda.synchronize(device)
            alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
            del xb, yb, sb, loss
            model.zero_grad(set_to_none=True)
            break
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            if cand_bs <= min_bs:
                break
            cand_bs = max(min_bs, (int(cand_bs * 0.8) // 2) * 2)
    return cand_bs, round(alloc_gb, 2), round(res_gb, 2)


def train_sparse_3d_model(
    model: nn.Module,
    staged: list[DeviceSample],
    *,
    device: torch.device,
    patch_size: tuple[int, int, int] = (128, 128, 128),
    steps: int = 240,
    batch_size: int | None = None,
    max_bs: int = 72,
    target_frac: float = 0.86,
    base_lr: float = 1.5e-3,
    max_lr: float = 3.0e-3,
    lr_ref_bs: float = 8.0,
    encoder_lr_scale: float = 1.0,
    seed: int = 42,
    tag: str = "model",
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_amp = device.type == "cuda"
    model = model.to(device).train()
    loss_fn = MaskedSlabDiceBCELoss(error_weight=1.0, pos_weight=1.0)

    if batch_size is None:
        bs, pa_gb, pr_gb = autotune_batch_size(
            model,
            loss_fn,
            patch_size,
            device,
            target_frac=target_frac,
            min_bs=2,
            max_bs=max_bs,
        )
    else:
        bs, pa_gb, pr_gb = batch_size, 0.0, 0.0

    lr = (
        min(max_lr, base_lr * math.sqrt(max(1.0, bs / lr_ref_bs)))
        if use_amp
        else base_lr
    )
    log(
        f"  [{tag}] batch_size={bs} @ {patch_size} | lr={lr:.5f} | probe VRAM={pa_gb:.1f}GB alloc / {pr_gb:.1f}GB res"
    )

    adam_kw: dict[str, Any] = {"weight_decay": 1e-4}
    if use_amp:
        adam_kw["fused"] = True
    if encoder_lr_scale < 1.0 and hasattr(model, "swinViT"):
        enc_ids = {id(p) for p in model.swinViT.parameters()}
        opt = torch.optim.AdamW(
            [
                {
                    "params": [
                        p
                        for p in model.parameters()
                        if id(p) in enc_ids and p.requires_grad
                    ],
                    "lr": lr * encoder_lr_scale,
                },
                {
                    "params": [
                        p
                        for p in model.parameters()
                        if id(p) not in enc_ids and p.requires_grad
                    ],
                    "lr": lr,
                },
            ],
            **adam_kw,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, **adam_kw)

    w_steps = min(20, max(1, steps // 5))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: (
            float(s + 1) / float(w_steps)
            if s < w_steps
            else 0.05
            + 0.95
            * 0.5
            * (
                1.0
                + math.cos(
                    math.pi * float(s - w_steps) / float(max(1, steps - w_steps))
                )
            )
        ),
    )

    xb = torch.empty(
        (bs, 1, *patch_size),
        device=device,
        dtype=torch.bfloat16 if use_amp else torch.float32,
    )
    yb = torch.empty((bs, 1, *patch_size), device=device, dtype=torch.float32)
    sb = torch.empty((bs, 1, *patch_size), device=device, dtype=torch.float32)
    t0, run_l = time.time(), 0.0

    for step in range(1, steps + 1):
        sample_device_batch(staged, xb, yb, sb, patch_size, rng)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(xb), yb, sb)
        else:
            loss = loss_fn(model(xb), yb, sb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        run_l += float(loss.detach())
        if step == 1 or step % max(1, steps // 4) == 0 or step == steps:
            avg = run_l / (1 if step == 1 else max(1, steps // 4))
            run_l = 0.0
            vs = ""
            if use_amp:
                pa_gb = max(pa_gb, torch.cuda.max_memory_allocated(device) / (1024**3))
                pr_gb = max(pr_gb, torch.cuda.max_memory_reserved(device) / (1024**3))
                vs = f" | PeakVRAM={pa_gb:.1f}/{pr_gb:.1f}GB"
            log(
                f"  [{tag}] step {step:>3}/{steps} (bs={bs}) | loss={avg:.4f} | elapsed={time.time() - t0:.1f}s{vs}"
            )

    del xb, yb, sb, opt
    if "loss" in locals():
        del loss
    model.zero_grad(set_to_none=True)
    if use_amp:
        torch.cuda.empty_cache()
    return model.eval(), {
        "batch_size": bs,
        "lr": round(lr, 6),
        "peak_alloc_gb": round(pa_gb, 2),
        "peak_reserved_gb": round(pr_gb, 2),
        "seconds": round(time.time() - t0, 1),
    }


@torch.no_grad()
def predict_full_volume(
    model: nn.Module,
    s: VolumeSample,
    device: torch.device,
    roi_size: tuple[int, int, int] = (128, 128, 128),
    sw_batch_size: int | None = None,
    clip_to_lung: bool = False,
) -> np.ndarray:
    """3D sliding-window inference (GPU windows in bf16, CPU Gaussian stitch, OOM halving)."""
    model.eval()
    if sw_batch_size is None:
        sw_bs = (8 if hasattr(model, "swinViT") else 24) if device.type == "cuda" else 2
    else:
        sw_bs = int(sw_batch_size)
    x_cpu = torch.from_numpy(s.ct[None, None])
    while True:
        try:
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = sliding_window_inference(
                        x_cpu,
                        roi_size=roi_size,
                        sw_batch_size=sw_bs,
                        predictor=model,
                        overlap=0.5,
                        mode="gaussian",
                        sw_device=device,
                        device=torch.device("cpu"),
                    )
            else:
                logits = sliding_window_inference(
                    x_cpu,
                    roi_size=roi_size,
                    sw_batch_size=sw_bs,
                    predictor=model,
                    overlap=0.5,
                    mode="gaussian",
                )
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if sw_bs <= 1:
                raise
            sw_bs = max(1, sw_bs // 2)
    probs = torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()
    del logits
    return (probs * s.lung.astype(np.float32)) if clip_to_lung else probs


def evaluate_predictions(
    samples: list[VolumeSample],
    prob_maps: list[np.ndarray],
    distal_erosion_iters: int = 1,
) -> dict[str, float]:
    dices, distals, vse, rse = [], [], [], []
    for s, p in zip(samples, prob_maps):
        pred = (p > 0.5).astype(np.uint8)
        dices.append(_dice_np(pred, s.airway))
        distals.append(
            _distal_recall_np(pred, s.airway, erosion_iters=distal_erosion_iters)
        )
        vp, vt = float(np.sum(pred)) * s.voxel_ml, float(np.sum(s.airway)) * s.voxel_ml
        vse.append((vp - vt) ** 2)
        rse.append((vp / s.lung_vol_l - vt / s.lung_vol_l) ** 2)
    return {
        "dice": float(np.mean(dices)),
        "distal_recall": float(np.mean(distals)),
        "vol_rmse_ml": float(np.sqrt(np.mean(vse))),
        "ratio_rmse_ml_per_l": float(np.sqrt(np.mean(rse))),
    }


def _build_pilot_model(
    arch: str, patch: tuple[int, int, int], ssl_path: Path
) -> tuple[nn.Module, dict[str, Any]]:
    if arch == "resunet":
        return build_resunet3d(), {
            "steps": 240,
            "max_bs": 72,
            "target_frac": 0.86,
            "base_lr": 1.5e-3,
            "max_lr": 3e-3,
            "lr_ref_bs": 8.0,
        }
    model, loaded = build_ssl_swin_unetr3d(48, patch, False, ssl_path)
    if loaded[0] < 100:
        raise ValueError("Check Swin checkpoint compatibility")
    return model, {
        "steps": 360,
        "max_bs": 28,
        "target_frac": 0.88,
        "base_lr": 6e-4,
        "max_lr": 1e-3,
        "lr_ref_bs": 4.0,
        "encoder_lr_scale": 0.35,
    }


def _train_phase(
    train_samples: list[VolumeSample],
    test_samples: list[VolumeSample],
    slab_masks: list[np.ndarray],
    phase_suffix: str,
    dev: torch.device,
    patch: tuple[int, int, int],
    ssl_path: Path,
    output: Path,
    seed: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[np.ndarray]]]:
    staged = stage_samples_on_device(train_samples, slab_masks, dev, seed=seed)
    models_meta: dict[str, dict[str, Any]] = {}
    phase_probs: dict[str, list[np.ndarray]] = {}
    for arch in ("resunet", "swin"):
        tag = f"{arch}_{phase_suffix}"
        model, opt = _build_pilot_model(arch, patch, ssl_path)
        model, stats = train_sparse_3d_model(
            model, staged, device=dev, patch_size=patch, tag=tag, seed=seed, **opt
        )
        torch.save(model.state_dict(), output / f"{tag}.pt")
        pred = [predict_full_volume(model, s, dev, patch) for s in test_samples]
        phase_probs[tag] = pred
        models_meta[tag] = {**stats, **evaluate_predictions(test_samples, pred, 2)}
        del model
        torch.cuda.empty_cache()
    del staged
    torch.cuda.empty_cache()
    return models_meta, phase_probs


def run(aeropath_dir: Path, ssl_path: Path, output: Path, seed: int = 42):
    """Fit all four V3 pilot predictors (15% and 100% slabs) and freeze slab records."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Pilot training requires a CUDA GPU supporting BF16")
    if not ssl_path.is_file():
        raise FileNotFoundError(ssl_path)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    patch = (128, 128, 128)
    dev = torch.device("cuda")
    data = load_aeropath_dataset(aeropath_dir, 1.0, patch)
    if len(data) != 27:
        raise ValueError("Expected 27 complete AeroPath cases")
    train = [x for i, x in enumerate(data) if i % 3 != 2]
    test = [x for i, x in enumerate(data) if i % 3 == 2]
    rng = np.random.default_rng(seed)
    m15 = [build_sparse_slab_mask(s.ct.shape, 0.15, 8, rng) for s in train]
    m100 = [np.ones(s.ct.shape, dtype=np.uint8) for s in train]

    models_meta: dict[str, dict[str, Any]] = {}
    all_probs: dict[str, list[np.ndarray]] = {}
    for suffix, masks in (("15", m15), ("100", m100)):
        meta, probs = _train_phase(
            train, test, masks, suffix, dev, patch, ssl_path, output, seed
        )
        models_meta.update(meta)
        all_probs.update(probs)

    model_order = ("resunet_15", "swin_15", "resunet_100", "swin_100")
    pairs_records = {
        f"{a}__vs__{b}": build_slab_records(
            test, all_probs[a], all_probs[b], slab_slices=8
        )
        for a, b in combinations(model_order, 2)
    }
    primary_records = pairs_records["resunet_15__vs__swin_15"]
    (output / "records.json").write_text(
        json.dumps(primary_records, default=lambda v: v.tolist(), allow_nan=False)
    )
    slabs_payload = {"seed": seed, "models": models_meta, "pairs": pairs_records}
    (output / "slabs.json").write_text(
        json.dumps(slabs_payload, default=lambda v: v.tolist(), allow_nan=False)
    )
    sampling = {
        pair_name: monte_carlo_benchmark(
            recs,
            n_trials=2000,
            seed=seed,
            include_disagreement_pps=True,
            include_systematic_z=True,
            include_proportionator_z=True,
        )
        for pair_name, recs in pairs_records.items()
    }
    results = {
        "seed": seed,
        "test_ids": [s.patient_id for s in test],
        "models": models_meta,
        "sampling": sampling["resunet_15__vs__swin_15"],
        "all_pairs_sampling": sampling,
    }
    (output / "report.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aeropath_dir", type=Path)
    parser.add_argument("ssl_path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.aeropath_dir, args.ssl_path, args.output)
