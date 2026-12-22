# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Clean-room GPL-2.0 GPU/CPU runner & importer for Windows Warp 1.0.9 BoxNet2 models.

Implements exact Windows Warp 1.0.9 BoxNet2 preprocessing & postprocessing:
- Anti-aliased 8.0 A/px resampling
- Cosine-tapered Fourier bandpass (250 A high-pass, 16.5 A low-pass) + central-half normalization
- 512x512 overlapping tiles with 384x384 valid interior (64 px margin)
- Single neural forward pass per micrograph via ONNXRuntime-GPU (CUDA 12.x / Blackwell safe) or PyTorch
- Instant multi-setting CPU sweep over (threshold, diameter, mask_distance) from the single probability map
- Exact Warp-compatible 8.0 A/px binary float32 TIFF contaminant mask output
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

BOXNET2_TARGET_ANGPIX: float = 8.0
BOXNET2_TILE_SIZE: int = 512
BOXNET2_VALID_INTERIOR: int = 384
BOXNET2_MARGIN: int = (BOXNET2_TILE_SIZE - BOXNET2_VALID_INTERIOR) // 2


@dataclass(frozen=True)
class PickPreset:
    """Single picking hyperparameter setting."""

    preset_id: str
    engine: str  # "boxnet3" | "boxnet2"
    threshold: float
    diameter_angst: float
    mask_distance_angst: float


@dataclass
class BoxNet2TileMeta:
    orig_height: int
    orig_width: int
    n_rows: int
    n_cols: int
    tile_size: int = BOXNET2_TILE_SIZE
    valid_interior: int = BOXNET2_VALID_INTERIOR
    margin: int = BOXNET2_MARGIN


def resample_to_8_angpix(
    image: np.ndarray,
    src_angpix: float,
    target_angpix: float = BOXNET2_TARGET_ANGPIX,
) -> tuple[np.ndarray, float, float]:
    """Resample a 2D micrograph to exact 8.0 A/px via anti-aliased area averaging."""
    if src_angpix <= 0 or target_angpix <= 0:
        raise ValueError(f"Pixel sizes must be positive (got src={src_angpix}, target={target_angpix})")
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D micrograph, got shape {arr.shape}")
    if np.isclose(src_angpix, target_angpix, rtol=1e-4, atol=1e-5):
        return arr.copy(), 1.0, 1.0

    h, w = arr.shape
    ratio = src_angpix / target_angpix
    new_h = max(2, int(round(h * ratio / 2.0)) * 2)
    new_w = max(2, int(round(w * ratio / 2.0)) * 2)
    scale_y = new_h / float(h)
    scale_x = new_w / float(w)
    if new_h == h and new_w == w:
        return arr.copy(), 1.0, 1.0

    if new_h < h and new_w < w and (h % new_h == 0) and (w % new_w == 0):
        fy = h // new_h
        fx = w // new_w
        out = arr.reshape(new_h, fy, new_w, fx).mean(axis=(1, 3), dtype=np.float32)
        return np.ascontiguousarray(out, dtype=np.float32), scale_y, scale_x

    mode = Image.Resampling.BOX if (new_h <= h and new_w <= w) else Image.Resampling.BILINEAR
    pil_in = Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32), mode="F")
    pil_out = pil_in.resize((new_w, new_h), mode)
    return np.asarray(pil_out, dtype=np.float32), scale_y, scale_x


def preprocess_boxnet2_image(
    image_8a: np.ndarray,
    *,
    angpix: float = BOXNET2_TARGET_ANGPIX,
    highpass_angst: float = 250.0,
    lowpass_angst: float | None = 16.5,
    invert_contrast: bool = False,
    clip_sigma: float = 6.0,
) -> np.ndarray:
    """Apply Warp 1.0.9 BoxNet2 Fourier bandpass and central-half normalization."""
    arr = np.asarray(image_8a, dtype=np.float32)
    h, w = arr.shape
    if h >= 8 and w >= 8 and (highpass_angst > 0 or lowpass_angst):
        fy = np.fft.fftfreq(h, d=angpix)[:, None]
        fx = np.fft.rfftfreq(w, d=angpix)[None, :]
        freq = np.sqrt(fx * fx + fy * fy)
        filt = np.ones_like(freq, dtype=np.float32)
        if highpass_angst > 0:
            f_hp = 1.0 / highpass_angst
            t_hp = np.clip((freq - 0.5 * f_hp) / max(0.5 * f_hp, 1e-8), 0.0, 1.0)
            filt *= (0.5 - 0.5 * np.cos(np.pi * t_hp)).astype(np.float32)
        if lowpass_angst is not None and lowpass_angst > 2.0 * angpix:
            f_lp = 1.0 / lowpass_angst
            f_nyq = 0.5 / angpix
            if f_lp < f_nyq:
                t_lp = np.clip((freq - f_lp) / max(f_nyq - f_lp, 1e-8), 0.0, 1.0)
                filt *= (0.5 + 0.5 * np.cos(np.pi * t_lp)).astype(np.float32)
        arr = np.fft.irfft2(np.fft.rfft2(arr) * filt, s=(h, w)).astype(np.float32)

    y0, y1 = h // 4, h - h // 4
    x0, x1 = w // 4, w - w // 4
    central = arr[y0:y1, x0:x1] if (y1 > y0 and x1 > x0) else arr
    mean = float(np.mean(central))
    std = float(np.std(central))
    if not np.isfinite(std) or std < 1e-6:
        std = float(np.std(arr))
    if not np.isfinite(std) or std < 1e-6:
        std = 1.0

    norm = (arr - mean) / std
    if invert_contrast:
        norm = -norm
    if clip_sigma > 0:
        norm = np.clip(norm, -clip_sigma, clip_sigma)
    return np.ascontiguousarray(norm, dtype=np.float32)


def extract_boxnet2_tiles(
    image_8a: np.ndarray,
    tile_size: int = BOXNET2_TILE_SIZE,
    valid_interior: int = BOXNET2_VALID_INTERIOR,
) -> tuple[np.ndarray, BoxNet2TileMeta]:
    """Slice 8 A/px image into overlapping 512x512 tiles with 384x384 valid interior."""
    margin = (tile_size - valid_interior) // 2
    arr = np.asarray(image_8a, dtype=np.float32)
    h, w = arr.shape
    n_rows = max(1, int(np.ceil(h / valid_interior)))
    n_cols = max(1, int(np.ceil(w / valid_interior)))
    pad_bottom = n_rows * valid_interior - h + margin
    pad_right = n_cols * valid_interior - w + margin
    padded = np.pad(
        arr,
        pad_width=((margin, pad_bottom), (margin, pad_right)),
        mode="reflect" if (h > 1 and w > 1) else "edge",
    )
    tiles = np.empty((n_rows * n_cols, tile_size, tile_size), dtype=np.float32)
    idx = 0
    for r in range(n_rows):
        y = r * valid_interior
        for c in range(n_cols):
            x = c * valid_interior
            tiles[idx] = padded[y : y + tile_size, x : x + tile_size]
            idx += 1
    meta = BoxNet2TileMeta(h, w, n_rows, n_cols, tile_size, valid_interior, margin)
    return tiles, meta


def stitch_boxnet2_tiles(tile_outputs: np.ndarray, meta: BoxNet2TileMeta) -> np.ndarray:
    """Stitch valid 384x384 interiors back into a full (C, H, W) probability map."""
    out = np.asarray(tile_outputs, dtype=np.float32)
    if out.ndim == 3:
        out = out[:, None, :, :]
    elif out.ndim == 4 and out.shape[1] == meta.tile_size and out.shape[2] == meta.tile_size and out.shape[3] <= 8:
        out = np.transpose(out, (0, 3, 1, 2))
    n_channels = out.shape[1]
    full_h = meta.n_rows * meta.valid_interior
    full_w = meta.n_cols * meta.valid_interior
    stitched = np.zeros((n_channels, full_h, full_w), dtype=np.float32)
    m = meta.margin
    v = meta.valid_interior
    idx = 0
    for r in range(meta.n_rows):
        y = r * v
        for c in range(meta.n_cols):
            x = c * v
            stitched[:, y : y + v, x : x + v] = out[idx, :, m : m + v, m : m + v]
            idx += 1
    return stitched[:, : meta.orig_height, : meta.orig_width]


def _ensure_softmax(probs: np.ndarray) -> np.ndarray:
    """Convert raw logits to softmax probabilities if values fall outside [0, 1] or don't sum to 1."""
    if probs.shape[0] <= 1:
        if float(probs.min()) < 0.0 or float(probs.max()) > 1.0:
            return 1.0 / (1.0 + np.exp(-np.clip(probs, -30.0, 30.0)))
        return probs
    col_sum = probs.sum(axis=0)
    if float(probs.min()) < -1e-3 or float(probs.max()) > 1.001 or not np.allclose(col_sum, 1.0, atol=0.05):
        shifted = probs - probs.max(axis=0, keepdims=True)
        ex = np.exp(np.clip(shifted, -40.0, 0.0))
        return ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-8)
    return probs


def extract_mask_from_probs(probs_chw: np.ndarray, min_component_px: int = 20) -> tuple[np.ndarray, float]:
    """Extract binary contaminant mask (H, W) float32 at 8 A/px + percentage matching Warp's rule."""
    probs = _ensure_softmax(probs_chw)
    h, w = probs.shape[1], probs.shape[2]
    if probs.shape[0] < 3:
        return np.zeros((h, w), dtype=np.float32), 0.0
    argmax = np.argmax(probs, axis=0)
    raw_mask = argmax == 2
    labeled, n_comp = ndimage.label(raw_mask)
    if n_comp > 0:
        counts = np.bincount(labeled.ravel())
        keep = counts >= min_component_px
        keep[0] = False
        clean_mask = keep[labeled]
    else:
        clean_mask = raw_mask
    mask_f32 = clean_mask.astype(np.float32)
    pct = float(mask_f32.mean() * 100.0)
    return mask_f32, pct


def sweep_picks_from_probmap(
    probs_chw: np.ndarray,
    mask_8a: np.ndarray,
    *,
    scale_x: float,
    scale_y: float,
    presets: Sequence[PickPreset],
    angpix_8a: float = BOXNET2_TARGET_ANGPIX,
) -> dict[str, list[tuple[float, float, float]]]:
    """Evaluate N picking presets on CPU in milliseconds from a single BoxNet2 forward pass.

    Returns {preset_id: [(x_src_px, y_src_px, score), ...]}.
    """
    probs = _ensure_softmax(probs_chw)
    h, w = probs.shape[1], probs.shape[2]
    if probs.shape[0] >= 2:
        argmax = np.argmax(probs, axis=0)
        p_part = np.where(argmax == 1, probs[1], 0.0).astype(np.float32)
    else:
        p_part = probs[0].astype(np.float32)

    # Precompute exact Euclidean distance transform in Angstrom ONCE for all presets!
    has_mask = bool(np.any(mask_8a >= 0.5))
    if has_mask:
        dist_angst = ndimage.distance_transform_edt(mask_8a < 0.5).astype(np.float32) * angpix_8a
    else:
        dist_angst = None

    results: dict[str, list[tuple[float, float, float]]] = {}
    for preset in presets:
        thr = float(preset.threshold)
        diam_px = max(2.0, float(preset.diameter_angst) / angpix_8a)
        border_px = max(1, int(round(diam_px * 0.8)))
        min_clear_angst = 0.5 * float(preset.diameter_angst) + float(preset.mask_distance_angst)

        above = p_part >= thr
        labeled, n_comp = ndimage.label(above)
        if n_comp == 0:
            results[preset.preset_id] = []
            continue

        # Compute weighted/unweighted centroids, extents, and peak scores per connected component
        slices = ndimage.find_objects(labeled)
        cand_xy: list[tuple[float, float]] = []
        cand_score: list[float] = []
        cand_extent: list[int] = []
        for comp_id, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            ys, xs = np.where(labeled[slc] == comp_id)
            if ys.size == 0:
                continue
            cy = float(ys.mean() + slc[0].start)
            cx = float(xs.mean() + slc[1].start)
            if cx <= border_px or cy <= border_px or cx >= (w - border_px) or cy >= (h - border_px):
                continue
            iy = min(h - 1, max(0, int(round(cy))))
            ix = min(w - 1, max(0, int(round(cx))))
            if dist_angst is not None and dist_angst[iy, ix] < min_clear_angst:
                continue
            score = float(p_part[slc][ys, xs].max())
            cand_xy.append((cx, cy))
            cand_score.append(score)
            cand_extent.append(int(ys.size))

        if not cand_xy:
            results[preset.preset_id] = []
            continue

        # Non-maximum suppression matching Warp's minimum center spacing (diameter / 1.5)
        min_sep_px = diam_px / 1.5
        order = sorted(range(len(cand_xy)), key=lambda i: (cand_extent[i], cand_score[i]), reverse=True)
        pts_arr = np.asarray(cand_xy, dtype=np.float64)
        tree = cKDTree(pts_arr)
        suppressed = np.zeros(len(cand_xy), dtype=bool)
        kept: list[tuple[float, float, float]] = []
        for idx in order:
            if suppressed[idx]:
                continue
            cx, cy = cand_xy[idx]
            kept.append((cx / scale_x, cy / scale_y, cand_score[idx]))
            for nbr in tree.query_ball_point(pts_arr[idx], r=min_sep_px):
                if nbr != idx:
                    suppressed[nbr] = True
        results[preset.preset_id] = kept

    return results


class BoxNet2Session:
    """Loaded ONNXRuntime or PyTorch BoxNet2 model session (loaded once, amortized over all micrographs)."""

    def __init__(self, model_path: str | Path, gpu_id: int | None = 0) -> None:
        self.model_path = Path(model_path)
        self.backend = "unknown"
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._ort_nhwc: bool = True
        self._torch_model: Any = None
        self._torch_device: str = "cpu"

        ext = self.model_path.suffix.lower()
        if ext == ".onnx":
            import onnxruntime as ort  # type: ignore

            providers: list[Any] = []
            avail = ort.get_available_providers()
            if gpu_id is not None and gpu_id >= 0 and "CUDAExecutionProvider" in avail:
                providers.append(("CUDAExecutionProvider", {"device_id": int(gpu_id)}))
            providers.append("CPUExecutionProvider")
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)
            inp = self._ort_session.get_inputs()[0]
            self._ort_input_name = inp.name
            shape = inp.shape
            # Detect NHWC (N, 512, 512, 1) vs NCHW (N, 1, 512, 512)
            self._ort_nhwc = len(shape) == 4 and (shape[3] == 1 or shape[1] == BOXNET2_TILE_SIZE)
            self.backend = "onnxruntime-cuda" if "CUDAExecutionProvider" in self._ort_session.get_providers() else "onnxruntime-cpu"
        elif ext in (".pt", ".pth"):
            import torch  # type: ignore

            self._torch_device = f"cuda:{gpu_id}" if (gpu_id is not None and gpu_id >= 0 and torch.cuda.is_available()) else "cpu"
            self._torch_model = torch.jit.load(str(self.model_path), map_location=self._torch_device)
            self._torch_model.eval()
            self.backend = f"torch-{self._torch_device}"
        else:
            raise ValueError(
                f"Unsupported BoxNet2 model format: {self.model_path}. "
                "Convert Windows Warp 1.0.9 TF SavedModel to .onnx via `relion_warp boxnet2-import`."
            )

    def infer_tiles(self, tiles_nhw: np.ndarray, batch_size: int = 4) -> np.ndarray:
        """Run forward pass on (N, 512, 512) tiles -> (N, C, 512, 512) float32."""
        n = tiles_nhw.shape[0]
        outs: list[np.ndarray] = []
        if self._ort_session is not None:
            for b0 in range(0, n, batch_size):
                batch = tiles_nhw[b0 : b0 + batch_size]
                x = batch[:, :, :, None] if self._ort_nhwc else batch[:, None, :, :]
                y = self._ort_session.run(None, {self._ort_input_name: np.ascontiguousarray(x, dtype=np.float32)})[0]
                outs.append(np.asarray(y, dtype=np.float32))
            return np.concatenate(outs, axis=0)

        import torch  # type: ignore

        with torch.inference_mode():
            for b0 in range(0, n, batch_size):
                batch = torch.from_numpy(tiles_nhw[b0 : b0 + batch_size]).unsqueeze(1).to(self._torch_device)
                y = self._torch_model(batch)
                outs.append(y.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    def close(self) -> None:
        self._ort_session = None
        if self._torch_model is not None:
            self._torch_model = None
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def infer_micrograph_boxnet2(
    image: np.ndarray,
    src_angpix: float,
    session_or_fn: BoxNet2Session | Callable[[np.ndarray], np.ndarray],
    *,
    presets: Sequence[PickPreset],
    invert_contrast: bool = False,
    mask_out_tif: Path | None = None,
) -> tuple[dict[str, list[tuple[float, float, float]]], np.ndarray, float]:
    """Run BoxNet2 ONCE on a 2D micrograph, save 8 A/px TIFF mask, and sweep all presets."""
    img8, sx, sy = resample_to_8_angpix(image, src_angpix, BOXNET2_TARGET_ANGPIX)
    norm8 = preprocess_boxnet2_image(img8, invert_contrast=invert_contrast)
    tiles, meta = extract_boxnet2_tiles(norm8)
    raw_out = session_or_fn.infer_tiles(tiles) if isinstance(session_or_fn, BoxNet2Session) else session_or_fn(tiles)
    probs_chw = stitch_boxnet2_tiles(raw_out, meta)
    mask_8a, mask_pct = extract_mask_from_probs(probs_chw)

    if mask_out_tif is not None:
        import tifffile  # type: ignore

        mask_out_tif.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(mask_out_tif), mask_8a.astype(np.float32))

    picks_by_preset = sweep_picks_from_probmap(probs_chw, mask_8a, scale_x=sx, scale_y=sy, presets=presets)
    return picks_by_preset, mask_8a, mask_pct


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_boxnet2_import(args: argparse.Namespace) -> int:
    """Import or convert Windows Warp 1.0.9 BoxNet2 models into RELION_WARP_MODEL_DIR/boxnet2."""
    default_target = Path(
        os.environ.get("RELION_WARP_MODEL_DIR")
        or (Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "relion_neon" / "warp_models")
    ) / "boxnet2"
    target_dir = Path(args.target_dir).expanduser() if args.target_dir else default_target

    if args.neon_dry_run:
        print(
            json.dumps(
                {
                    "action": "boxnet2-import",
                    "target_dir": str(target_dir),
                    "import_dir": args.import_dir,
                    "msi": args.msi,
                    "url": args.url,
                    "model_name": args.model_name,
                },
                indent=2,
            )
        )
        return 0

    target_dir.mkdir(parents=True, exist_ok=True)
    work_src: Path | None = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="boxnet2_import_")

    try:
        tmp_dir = Path(tmp_ctx.name)
        if args.url:
            dl_name = Path(args.url.split("?")[0]).name or f"{args.model_name}.bin"
            dl_path = tmp_dir / dl_name
            print(f"[boxnet2-import] Downloading {args.url} -> {dl_path}")
            urllib.request.urlretrieve(args.url, str(dl_path))
            if dl_path.suffix.lower() in (".onnx", ".pt", ".pth"):
                dst = target_dir / dl_path.name
                shutil.copy2(dl_path, dst)
                print(f"[boxnet2-import] Installed {dst} (sha256={_sha256_file(dst)})")
                return 0
            if dl_path.suffix.lower() == ".msi":
                args.msi = str(dl_path)
            else:
                shutil.unpack_archive(str(dl_path), str(tmp_dir / "unpacked"))
                work_src = tmp_dir / "unpacked"

        if args.msi:
            msi_path = Path(args.msi).expanduser()
            if not msi_path.is_file():
                raise FileNotFoundError(f"MSI file not found: {msi_path}")
            extracted = tmp_dir / "msi_extracted"
            extracted.mkdir(parents=True, exist_ok=True)
            if shutil.which("msiextract"):
                subprocess.run(["msiextract", "-C", str(extracted), str(msi_path)], check=True)
            elif shutil.which("7z"):
                subprocess.run(["7z", "x", f"-o{extracted}", str(msi_path)], check=True)
            else:
                raise RuntimeError("Need `msiextract` (msitools) or `7z` (p7zip) to unpack Warp_1.0.9.msi.")
            work_src = extracted

        if args.import_dir:
            work_src = Path(args.import_dir).expanduser()
            if not work_src.exists():
                raise FileNotFoundError(f"Import directory not found: {work_src}")

        if work_src is None:
            print(
                "[boxnet2-import] Specify --import-dir <Warp/boxnet2models>, --msi <Warp_1.0.9.msi>, or --url <archive/onnx>.",
                file=sys.stderr,
            )
            return 1

        imported: list[dict[str, Any]] = []
        # 1. Direct ONNX / PyTorch models
        for cand in sorted(work_src.rglob("*")):
            if cand.is_file() and cand.suffix.lower() in (".onnx", ".pt", ".pth") and "boxnet2" in cand.name.lower():
                dst = target_dir / cand.name
                if dst.exists() and not args.overwrite:
                    imported.append({"model": str(dst), "status": "exists"})
                    continue
                shutil.copy2(cand, dst)
                imported.append({"model": str(dst), "sha256": _sha256_file(dst), "status": "copied"})

        # 2. Windows Warp 1.0.9 TensorFlow SavedModels (saved_model.pb) -> convert to ONNX if tf2onnx installed
        for pb in sorted(work_src.rglob("saved_model.pb")):
            sm_dir = pb.parent
            model_name = sm_dir.name
            onnx_out = target_dir / f"{model_name}.onnx"
            if onnx_out.exists() and not args.overwrite:
                imported.append({"model": str(onnx_out), "status": "exists"})
                continue
            conv = subprocess.run(
                [sys.executable, "-m", "tf2onnx.convert", "--saved-model", str(sm_dir), "--output", str(onnx_out), "--opset", "13"],
                capture_output=True,
                text=True,
                check=False,
            )
            if conv.returncode == 0 and onnx_out.is_file():
                imported.append({"model": str(onnx_out), "sha256": _sha256_file(onnx_out), "status": "converted_onnx"})
            else:
                # Copy raw SavedModel so user can convert later
                dst_sm = target_dir / model_name
                if dst_sm.exists() and args.overwrite:
                    shutil.rmtree(dst_sm)
                if not dst_sm.exists():
                    shutil.copytree(sm_dir, dst_sm)
                imported.append(
                    {
                        "model": str(dst_sm),
                        "status": "copied_savedmodel_needs_tf2onnx",
                        "hint": f"python -m tf2onnx.convert --saved-model {dst_sm} --output {onnx_out} --opset 13",
                    }
                )

        print(json.dumps({"target_dir": str(target_dir), "imported": imported}, indent=2))
        return 0 if imported else 1
    finally:
        tmp_ctx.cleanup()
