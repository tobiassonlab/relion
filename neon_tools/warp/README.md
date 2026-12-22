# Warp / WarpTools Out-of-Process Integration (`neon_tools/warp/`)

This directory provides a license-clean, out-of-process integration of **Warp / WarpTools** (`warpem/warp`, `GPL-3.0-only`) into **RELION-5 Neon** (`GPL-2.0-or-later`).

## License Isolation Policy

- Core RELION-5 Neon C++/CUDA binaries (`relion_lib`) **never** link against or embed GPL-3.0 Warp C#/C++ source code.
- `neon_tools/warp/` contains original `GPL-2.0-or-later` Python orchestration, RELION-5 STAR/optics and Bayesian Polishing metadata translators, clean-room Windows Warp 1.0.9 BoxNet2 ONNX/PyTorch inference, Euclidean distance-transform contaminant mask filtering, and Okabe-Ito diagnostic PDF reporting.
- Upstream `WarpTools` / `WarpWorker2` binaries live in a dedicated isolated conda environment (`warp-neon`) and are invoked strictly out-of-process via `subprocess`. The verbatim upstream GPL-3.0 license is preserved in [`LICENSE`](LICENSE).

## Installation

Install via RELION-5 Neon's unified installer or directly:

```bash
./scripts/install_relion_neon.sh --tools warp
# Or directly:
./neon_tools/warp/install_warp_env.sh --from-source   # Recommended: fixed upstream main (gain-corrected extraction + WarpWorker2 StackResident)
./neon_tools/warp/install_warp_env.sh --from-conda    # Prebuilt warpem conda package
```

## Model Provisioning (BoxNet3 & BoxNet2)

Set `RELION_WARP_MODEL_DIR` (or `WARP_MODELS`) to the directory holding your BoxNet models, or pass `--boxnet_model` / `--boxnet2_model` directly:

- **BoxNet3 (Linux WarpTools TorchSharp `.pt`)**: e.g. `boxnet3/BoxNet_20220403_191253.pt`.
- **BoxNet2 (Classic Windows Warp 1.0.9)**: import/convert `BoxNet2Mask_20180918` / `BoxNet2_20180602` via:
  ```bash
  relion_warp boxnet2-import --import-dir /path/to/Warp/boxnet2models
  # Or directly from a Warp 1.0.9 installer archive:
  relion_warp boxnet2-import --msi /path/to/Warp_1.0.9.msi
  ```

## CLI Subcommands (`relion_warp`)

- `relion_warp probe` : Inspect detected `WarpTools`/`WarpWorker2` capabilities, GPUs, VRAM, and BoxNet models.
- `relion_warp preprocess` : Single-round all-in-one Motion + CTF + Dose-Weighting + Dual BoxNet2/BoxNet3 multi-setting sweep + optional movie-level extraction (reads raw movies from NAS **once**).
- `relion_warp motion-ctf` : Warp Motion + CTF emitting RELION-5 `corrected_micrographs.star`, per-micrograph Bayesian Polishing `.star` metadata, `micrographs_ctf.star`, and `logfile.pdf`.
- `relion_warp ctf` : Zero-recompute `--reuse-from-warp` import, standalone `WarpTools fs_ctf`, or contaminant-masked CTF (`--mask_ctf`).
- `relion_warp boxnet` : Dual BoxNet3 / BoxNet2 picking + simultaneous multi-setting sweeps on Warp or native RELION micrographs, emitting `autopick.star`, `pick_presets/`, `warp_masks.star`, and `logfile.pdf`.
- `relion_warp boxnet2-import` : Import and convert classic Windows Warp 1.0.9 BoxNet2 models (from a local `boxnet2models/` folder, `.msi` archive, or URL) to ONNXRuntime-GPU format.
- `relion_warp mask-filter` : Universal Euclidean distance-transform contaminant mask filter for any Topaz, LoG, Template, BoxNet `autopick.star`, `particles.star`, or `micrographs.star`.
- `relion_warp mask-micrographs` : Soft-feathered cosine contaminant masking of micrographs for CTFFIND or external CTF tools, emitting `masked_micrographs.star` and `mask_map.json`.
- `relion_warp ctf-restore` : Restore untouched original `_rlnMicrographName` paths in `micrographs_ctf.star` after masked CTFFIND while preserving `.ctf` power spectra and `_ctffind4.log` files.
- `relion_warp extract` : Flexible `--source movie|micrograph` extraction emitting full RELION-5 `particles.star` ready for direct Bayesian Polishing.
- `relion_warp import-polish` : Import an existing external Windows Warp 1.0.9 or standalone Linux WarpTools folder directly into RELION-5 `Refine3D` / `CtfRefine` / `Bayesian Polishing`.
