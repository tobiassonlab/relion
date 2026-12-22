#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2024 Yun-Tao Liu (upstream spIsoNet) & 2026 RELION-5 Neon contributors
# See neon_tools/spisonet/LICENSE for full MIT license terms.
"""Persistent /dev/shm worker daemon for spIsoNet (RELION-5 Neon).

Mirrors relion/neon_tools/blush/daemon.py:
- PR_SET_PDEATHSIG + parent PID watchdog + optional idle timeout
- 0o600 Unix domain socket + private 0o700 /dev/shm scratch workspace
- Keeps PyTorch / CUDA context warm across Refine3D iterations (eliminating
  5-7 conda-activate subprocess spawns/iter and 20 s/iter sleep barriers)
- Coordinates half1/half2 barrier in-memory with instant error propagation
- Runs exact (N, N, N) GPU 3DFSC (via neon_diag.fsc3d), in-RAM subvolume
  cropping, and 11 GB-safe AMP directly in-process on the bound GPU
- Releases PyTorch caching-allocator VRAM after every request so RELION's
  next E-step has full GPU memory, and cleans up /dev/shm + socket on
  atexit / SIGTERM / SIGINT.
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import torch


def _set_pdeathsig():
    """Ask the Linux kernel to send SIGTERM if our parent process dies."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        except Exception:
            pass


def _resolve_device(gpu_arg) -> str:
    """Resolve target PyTorch device without mutating CUDA_VISIBLE_DEVICES."""
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return "cpu"
    device_count = torch.cuda.device_count()
    if gpu_arg is None:
        return "cuda:0"
    raw = str(gpu_arg).strip()
    if raw == "":
        return "cuda:0"
    if raw.lower() in ("cpu", "none", "nodevfiles", "off"):
        return "cpu"
    # Match ONLY standalone signed integer tokens (never hyphens inside Slurm GPU UUIDs!)
    for tok in re.split(r"[,\s]+", raw):
        tok = tok.strip()
        if not tok:
            continue
        if re.fullmatch(r"-?\d+", tok):
            n = int(tok)
            if n < 0:
                return "cpu"
            if n < device_count:
                return f"cuda:{n}"
    return "cuda:0"


def _create_shm_scratch_dir(min_free_bytes: int = 1024 * 1024 * 1024) -> str:
    """Create a private 0o700 scratch directory in /dev/shm (falling back to tempdir)."""
    uid = os.getuid()
    pid = os.getpid()
    base = None
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK):
        try:
            st = os.statvfs("/dev/shm")
            free_bytes = st.f_bavail * st.f_frsize
            if free_bytes >= min_free_bytes:
                base = "/dev/shm"
        except OSError:
            base = None
    if base is None:
        base = tempfile.gettempdir()

    old_umask = os.umask(0o077)
    try:
        path = tempfile.mkdtemp(prefix=f"spisonet_neon_{uid}_{pid}_", dir=base)
        os.chmod(path, 0o700)
        return path
    finally:
        os.umask(old_umask)


def _atomic_write_mrc(path: str, data: np.ndarray, voxel_size: float) -> None:
    """Write MRC atomically via same-directory temp file + os.replace."""
    import mrcfile

    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".spisonet_mrc_", suffix=".mrc", dir=parent)
    os.close(fd)
    try:
        with mrcfile.new(tmp_path, overwrite=True) as mrc:
            mrc.set_data(np.asarray(data, dtype=np.float32))
            mrc.voxel_size = tuple([float(voxel_size)] * 3)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _safe_lowpass_inplace(mrc_path: str, limit_resolution: float, sampling: float) -> None:
    """Race-free lowpass filter using unique same-dir tempfile + atomic replace."""
    parent = os.path.dirname(os.path.abspath(mrc_path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".spisonet_lp_", suffix=".mrc", dir=parent)
    os.close(fd)
    try:
        subprocess.run(
            [
                "relion_image_handler",
                "--i", mrc_path,
                "--o", tmp_path,
                "--lowpass", str(limit_resolution),
                "--angpix", str(sampling),
            ],
            check=True,
        )
        os.replace(tmp_path, mrc_path)
    except FileNotFoundError:
        import mrcfile
        from spIsoNet.util.FSC import lowpass as _lp_vol

        with mrcfile.open(mrc_path, "r") as mrc:
            vol = np.array(mrc.data, dtype=np.float32, copy=True)
        vol_lp = _lp_vol(vol, float(limit_resolution), float(sampling))
        _atomic_write_mrc(mrc_path, vol_lp, sampling)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class _HalfBarrierState:
    """Per-iteration half1/half2 synchronization state with error propagation."""

    def __init__(self):
        self.half2_ready = threading.Event()
        self.done = threading.Event()
        self.error: str | None = None
        self.half1_pid: int | None = None
        self.half2_pid: int | None = None
        self.waiters_remaining = 2


class HalfBarrierCoordinator:
    """Thread-safe in-daemon barrier pairing half1 & half2 with PID liveness and error propagation."""

    def __init__(self, stop_event: threading.Event):
        self._lock = threading.Lock()
        self._states: dict[str, _HalfBarrierState] = {}
        self._stop_event = stop_event

    def _get_or_create(self, key: str) -> _HalfBarrierState:
        with self._lock:
            st = self._states.get(key)
            if st is None:
                st = _HalfBarrierState()
                self._states[key] = st
            return st

    def register_pid(self, key: str, half: str, pid: int | None) -> None:
        if not key or pid is None:
            return
        st = self._get_or_create(key)
        with self._lock:
            if half == "half1":
                st.half1_pid = int(pid)
            elif half == "half2":
                st.half2_pid = int(pid)

    def signal_error(self, key: str, message: str) -> None:
        if not key:
            return
        st = self._get_or_create(key)
        with self._lock:
            if st.error is None:
                st.error = message or "Peer half failed"
            st.half2_ready.set()
            st.done.set()

    def abort_all(self, message: str = "spIsoNet daemon shutting down") -> None:
        with self._lock:
            for st in self._states.values():
                if st.error is None:
                    st.error = message
                st.half2_ready.set()
                st.done.set()

    def _pid_alive(self, pid: int | None) -> bool:
        if pid is None or pid <= 1:
            return True
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _release_waiter(self, key: str, st: _HalfBarrierState) -> None:
        with self._lock:
            st.waiters_remaining -= 1
            if st.waiters_remaining <= 0 and self._states.get(key) is st:
                del self._states[key]

    def wait_half2(self, key: str, pid: int | None = None, timeout: float = 14400.0) -> None:
        """Called by half2: signal readiness and wait until half1 finishes or fails."""
        st = self._get_or_create(key)
        if pid is not None:
            self.register_pid(key, "half2", pid)
        st.half2_ready.set()
        t0 = time.monotonic()
        try:
            while not st.done.wait(timeout=0.5):
                if self._stop_event.is_set():
                    raise RuntimeError("spIsoNet daemon stopped while waiting for half1 completion")
                with self._lock:
                    h1_pid = st.half1_pid
                if not self._pid_alive(h1_pid) and not st.done.is_set():
                    self.signal_error(key, f"half1 client process (PID {h1_pid}) died unexpectedly")
                    break
                if time.monotonic() - t0 > timeout:
                    self.signal_error(key, f"Timed out waiting for half1 on barrier {key}")
                    break
            if st.error is not None:
                raise RuntimeError(st.error)
        finally:
            self._release_waiter(key, st)

    def run_half1(self, key: str, fn, pid: int | None = None, timeout: float = 14400.0):
        """Called by half1: wait for half2 readiness, run fn(), and wake half2 with status/error."""
        st = self._get_or_create(key)
        if pid is not None:
            self.register_pid(key, "half1", pid)
        t0 = time.monotonic()
        try:
            while not st.half2_ready.wait(timeout=0.5):
                if self._stop_event.is_set():
                    raise RuntimeError("spIsoNet daemon stopped while waiting for half2 readiness")
                with self._lock:
                    h2_pid = st.half2_pid
                if not self._pid_alive(h2_pid) and not st.half2_ready.is_set():
                    self.signal_error(key, f"half2 client process (PID {h2_pid}) died unexpectedly")
                    break
                if time.monotonic() - t0 > timeout:
                    self.signal_error(key, f"Timed out waiting for half2 on barrier {key}")
                    break
            if st.error is not None:
                raise RuntimeError(st.error)
            result = fn()
            return result
        except BaseException as exc:
            msg = f"{exc}\n{traceback.format_exc()}"
            self.signal_error(key, msg)
            raise
        finally:
            st.done.set()
            self._release_waiter(key, st)


class SpIsoNetDaemonServer:
    """Persistent Unix-socket spIsoNet worker server with hot CUDA context and /dev/shm scratch."""

    def __init__(
        self,
        socket_path: str,
        device_str: str = "cuda:0",
        default_amp: bool = True,
        parent_pid: int | None = None,
        idle_timeout: float = 0.0,
        detached: bool = False,
    ):
        self.socket_path = socket_path
        self.device_str = device_str
        self.device = torch.device(device_str)
        self.default_amp = bool(default_amp) and (self.device.type == "cuda")
        self.parent_pid = parent_pid
        self.idle_timeout = float(idle_timeout)
        self.detached = bool(detached)

        self.shm_dir = _create_shm_scratch_dir()
        self.stop_event = threading.Event()
        self._gpu_lock = threading.Lock()
        self._activity_lock = threading.Lock()
        self._last_activity = time.monotonic()
        self._active_requests = 0
        self.barrier = HalfBarrierCoordinator(self.stop_event)
        self.server_sock: socket.socket | None = None
        self._cleaned = False

    def _touch_activity(self) -> None:
        with self._activity_lock:
            self._last_activity = time.monotonic()

    def _release_cuda_memory(self) -> None:
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
                    if hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()
            except Exception:
                pass

    def _warmup(self) -> None:
        """Pre-import spIsoNet modules and initialize the CUDA context once at daemon startup."""
        os.environ.setdefault("MPLBACKEND", "Agg")
        import spIsoNet.bin.map_refine  # noqa: F401
        import spIsoNet.bin.spisonet  # noqa: F401
        import spIsoNet.models.network  # noqa: F401
        import spIsoNet.models.network_n2n  # noqa: F401
        import spIsoNet.util.FSC  # noqa: F401

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(self.device)
            _ = torch.zeros(1, device=self.device)
            torch.cuda.synchronize(self.device)
            self._release_cuda_memory()

    def _resolve_req_device(self, req: dict) -> torch.device:
        gpu_override = req.get("gpuID")
        if gpu_override is None:
            return self.device
        dev_str = _resolve_device(gpu_override)
        return torch.device(dev_str)

    def _run_reconstruct_pair(self, req: dict) -> dict:
        """Run a full RELION Refine3D half1+half2 spIsoNet iteration directly in-process."""
        import mrcfile
        from spIsoNet.bin.map_refine import map_refine_n2n
        from spIsoNet.bin.spisonet import ISONET
        from spIsoNet.util.FSC import FSC_weighting, combine_map_F, compute_3dfsc_neon, rotational_average

        mrc1_unfil = req["mrc1_unfil"]
        mrc2_unfil = req["mrc2_unfil"]
        mrc1_overwrite = req["mrc1_overwrite"]
        mrc2_overwrite = req["mrc2_overwrite"]
        fscn = req["fscn"]
        out_dir = req["output_dir"]
        sampling = float(req["sampling"])
        limit_resolution = float(req["limit_resolution"])
        refine_limit_res = float(req.get("refine_limit_res", limit_resolution))
        resolution_initial = req.get("resolution_initial")
        if resolution_initial is not None:
            resolution_initial = float(resolution_initial)

        mask_file = req.get("mask_file")
        if isinstance(mask_file, str) and mask_file.strip().lower() in ("", "none", "null"):
            mask_file = None

        pretrained_model = req.get("pretrained_model")
        if isinstance(pretrained_model, str) and pretrained_model.strip().lower() in ("", "none", "null"):
            pretrained_model = None

        epochs = int(req.get("epochs", 5))
        n_subvolume = int(req.get("n_subvolume", 1000))
        cube_size = int(req.get("cube_size", 64))
        predict_crop_size = int(req.get("predict_crop_size", 80))
        batch_size = req.get("batch_size")
        batch_size = int(batch_size) if batch_size is not None else None
        acc_batches = int(req.get("acc_batches", 2))
        alpha = float(req.get("alpha", 1.0))
        beta = float(req.get("beta", 0.5))
        ncpus = int(req.get("ncpus", min(16, os.cpu_count() or 1)))
        use_amp = bool(req.get("amp", req.get("mixed_precision", self.default_amp)))
        use_compile = bool(req.get("use_compile", False))
        use_3dfsd = bool(req.get("use_3dfsd", False))
        do_fsc_weighting = bool(req.get("do_fsc_weighting", True))
        awhiten = bool(req.get("awhiten", False))
        lowpass = bool(req.get("lowpass", True))
        keep_backups = bool(req.get("keep_backups", False))
        symmetry = str(req.get("symmetry", "C1"))
        data_star = req.get("data_star")

        dev = self._resolve_req_device(req)
        gpu_id = dev.index if dev.type == "cuda" and dev.index is not None else 0

        with mrcfile.open(mrc1_unfil, "r") as f1:
            emMap1 = np.array(f1.data, dtype=np.float32, copy=True)
        with mrcfile.open(mrc2_unfil, "r") as f2:
            emMap2 = np.array(f2.data, dtype=np.float32, copy=True)

        # Ensure exact voxel_size header on working unfil maps
        _atomic_write_mrc(mrc1_unfil, emMap1, sampling)
        _atomic_write_mrc(mrc2_unfil, emMap2, sampling)

        if mask_file is not None and os.path.isfile(mask_file):
            with mrcfile.open(mask_file, "r") as mf:
                mask_vol = np.array(mf.data, dtype=np.float32, copy=True)
        else:
            mask_file = None
            mask_vol = np.ones(emMap1.shape, dtype=np.float32)

        with self._gpu_lock:
            try:
                if dev.type == "cuda":
                    torch.cuda.set_device(dev)

                # Step 1: 3DFSC (exact (N, N, N) GPU via neon_diag.fsc3d) or 3DFSD
                if use_3dfsd and data_star and os.path.isfile(data_star):
                    fsd_low = resolution_initial if resolution_initial is not None else max(20.0, limit_resolution * 2.0)
                    ISONET().fsd3d(
                        star_file=data_star,
                        map_dim=int(emMap1.shape[0]),
                        apix=sampling,
                        o=fscn,
                        low_res=fsd_low,
                        high_res=limit_resolution,
                        sym=symmetry,
                    )
                    with mrcfile.open(fscn, "r") as mrc:
                        fsc_map = np.array(mrc.data, dtype=np.float32, copy=True)
                    fsc_backend = "fsd3d"
                else:
                    fsc_map, _, _, fsc_backend = compute_3dfsc_neon(
                        half1_path=mrc1_unfil,
                        half2_path=mrc2_unfil,
                        mask_path=mask_file,
                        voxel_size=sampling,
                        limit_res=limit_resolution,
                        cone_sampling_angle=10.0,
                        keep_highres=False,
                        gpu_id=gpu_id,
                        device="cuda" if dev.type == "cuda" else "cpu",
                        ncpus=ncpus,
                    )
                    _atomic_write_mrc(fscn, fsc_map, sampling)

                # Step 2: Optional FSC weighting
                if do_fsc_weighting:
                    fsc_curve = rotational_average(fsc_map)
                    emMap1 = FSC_weighting(emMap1, fsc_curve, weight=False)
                    emMap2 = FSC_weighting(emMap2, fsc_curve, weight=False)
                    _atomic_write_mrc(mrc1_unfil, emMap1, sampling)
                    _atomic_write_mrc(mrc2_unfil, emMap2, sampling)

                # Step 3: Direct in-process single-GPU N2N training + prediction with in-RAM subvolumes
                from spIsoNet.preprocessing.img_processing import normalize

                output_base1 = os.path.splitext(os.path.basename(mrc1_unfil))[0]
                output_base2 = os.path.splitext(os.path.basename(mrc2_unfil))[0]
                norm1 = normalize(emMap1, percentile=False)
                norm2 = normalize(emMap2, percentile=False)

                eff_bs = batch_size if batch_size is not None else 4
                out_map1, out_map2, _ = map_refine_n2n(
                    norm1,
                    norm2,
                    mask_vol,
                    fsc_map,
                    alpha=alpha,
                    beta=beta,
                    voxel_size=sampling,
                    epochs=epochs,
                    mixed_precision=use_amp,
                    output_dir=out_dir,
                    output_base1=output_base1,
                    output_base2=output_base2,
                    n_subvolume=n_subvolume,
                    pretrained_model=pretrained_model,
                    cube_size=cube_size,
                    predict_crop_size=predict_crop_size,
                    batch_size=eff_bs,
                    acc_batches=acc_batches,
                    limit_res=refine_limit_res,
                    device=dev,
                    use_compile=use_compile,
                    in_memory=True,
                    write_outputs=False,
                    return_maps=True,
                )

                # Step 4: Combine low-res corrected map with original high-res shell beyond refine_limit_res
                cor1 = combine_map_F(out_map1, emMap1, refine_limit_res, sampling, mask_data=mask_vol)
                cor2 = combine_map_F(out_map2, emMap2, refine_limit_res, sampling, mask_data=mask_vol)

                mrc1_cor = os.path.join(out_dir, f"corrected_{output_base1}.mrc")
                mrc2_cor = os.path.join(out_dir, f"corrected_{output_base2}.mrc")
                _atomic_write_mrc(mrc1_cor, cor1, sampling)
                _atomic_write_mrc(mrc2_cor, cor2, sampling)

                # Step 5: Optional angular whitening
                if awhiten:
                    aw_low = resolution_initial if resolution_initial is not None else max(20.0, limit_resolution * 2.0)
                    if keep_backups:
                        shutil.copy(mrc1_cor, os.path.join(out_dir, f"corrected_{output_base1}_backup.mrc"))
                        shutil.copy(mrc2_cor, os.path.join(out_dir, f"corrected_{output_base2}_backup.mrc"))
                    from spIsoNet.util.FSC import angular_whitening

                    cor1 = angular_whitening(cor1, sampling, aw_low, limit_resolution)
                    cor2 = angular_whitening(cor2, sampling, aw_low, limit_resolution)
                    _atomic_write_mrc(mrc1_cor, cor1, sampling)
                    _atomic_write_mrc(mrc2_cor, cor2, sampling)

                # Step 6: Atomically write final external_reconstruct maps
                _atomic_write_mrc(mrc1_overwrite, cor1, sampling)
                _atomic_write_mrc(mrc2_overwrite, cor2, sampling)

                # Step 7: Race-free lowpass
                if lowpass:
                    _safe_lowpass_inplace(mrc1_overwrite, limit_resolution, sampling)
                    _safe_lowpass_inplace(mrc2_overwrite, limit_resolution, sampling)

                return {"status": "ok", "fsc_backend": fsc_backend, "device": str(dev), "amp": use_amp}
            finally:
                self._release_cuda_memory()

    def _execute_rpc(self, req: dict) -> dict:
        cmd = req.get("cmd", "ping")

        if cmd == "ping":
            return {
                "status": "ok",
                "pid": os.getpid(),
                "device": self.device_str,
                "amp": self.default_amp,
                "shm_dir": self.shm_dir,
            }

        if cmd == "shutdown":
            self.request_stop()
            return {"status": "ok"}

        if cmd == "half_register":
            self.barrier.register_pid(req.get("barrier_key", ""), req.get("half", ""), req.get("pid"))
            return {"status": "ok"}

        if cmd == "half_error":
            self.barrier.signal_error(req.get("barrier_key", ""), req.get("message", "Peer error"))
            return {"status": "ok"}

        if cmd == "half_sync":
            key = req.get("barrier_key", "")
            half = req.get("half", "")
            pid = req.get("pid")
            timeout = float(req.get("timeout", 14400.0))
            if not key or half not in ("half1", "half2"):
                raise ValueError(f"Invalid half_sync request: key={key!r}, half={half!r}")
            if half == "half2":
                self.barrier.wait_half2(key, pid=pid, timeout=timeout)
                return {"status": "ok"}
            return self.barrier.run_half1(key, lambda: self._run_reconstruct_pair(req), pid=pid, timeout=timeout)

        if cmd == "reconstruct_pair":
            return self._run_reconstruct_pair(req)

        if cmd == "fsc3d":
            from spIsoNet.bin.spisonet import ISONET

            with self._gpu_lock:
                try:
                    ISONET().fsc3d(
                        h=req["h"],
                        h2=req["h2"],
                        mask=req.get("mask"),
                        o=req.get("o", "FSC3D.mrc"),
                        ncpus=int(req.get("ncpus", min(16, os.cpu_count() or 1))),
                        limit_res=req.get("limit_res"),
                        cone_sampling_angle=float(req.get("cone_sampling_angle", 10.0)),
                        keep_highres=bool(req.get("keep_highres", False)),
                        gpuID=req.get("gpuID", str(self.device.index) if self.device.type == "cuda" else "-1"),
                    )
                    return {"status": "ok"}
                finally:
                    self._release_cuda_memory()

        if cmd == "whitening":
            from spIsoNet.bin.spisonet import ISONET

            ISONET().whitening(
                h1=req["h1"],
                o=req.get("o", "whitening.mrc"),
                mask=req.get("mask"),
                high_res=float(req.get("high_res", 3.0)),
                low_res=float(req.get("low_res", 10.0)),
            )
            return {"status": "ok"}

        if cmd == "combine_map":
            from spIsoNet.bin.spisonet import ISONET

            ISONET().combine_map(
                low_map=req["low_map"],
                high_map=req["high_map"],
                out_map=req["out_map"],
                threshold_res=float(req["threshold_res"]),
                mask_file=req.get("mask_file"),
            )
            return {"status": "ok"}

        if cmd == "angular_whiten":
            from spIsoNet.bin.spisonet import ISONET

            ISONET().angular_whiten(
                in_name=req["in_name"],
                out_name=req["out_name"],
                low_res=float(req["low_res"]),
                high_res=float(req["high_res"]),
            )
            return {"status": "ok"}

        if cmd == "reconstruct":
            from spIsoNet.bin.spisonet import ISONET

            with self._gpu_lock:
                try:
                    ISONET().reconstruct(
                        i1=req["i1"],
                        i2=req.get("i2"),
                        aniso_file=req.get("aniso_file"),
                        mask=req.get("mask"),
                        independent=bool(req.get("independent", False)),
                        gpuID=req.get("gpuID", str(self.device.index) if self.device.type == "cuda" else "-1"),
                        alpha=float(req.get("alpha", 1.0)),
                        beta=float(req.get("beta", 0.5)),
                        limit_res=req.get("limit_res"),
                        ncpus=int(req.get("ncpus", min(16, os.cpu_count() or 1))),
                        output_dir=req.get("output_dir", "isonet_maps"),
                        pretrained_model=req.get("pretrained_model"),
                        reference=req.get("reference"),
                        ref_resolution=float(req.get("ref_resolution", 10.0)),
                        epochs=int(req.get("epochs", 30)),
                        n_subvolume=int(req.get("n_subvolume", 1000)),
                        cube_size=int(req.get("cube_size", 64)),
                        predict_crop_size=int(req.get("predict_crop_size", 80)),
                        batch_size=req.get("batch_size"),
                        acc_batches=int(req.get("acc_batches", 2)),
                        learning_rate=float(req.get("learning_rate", 3e-4)),
                        mixed_precision=bool(req.get("amp", req.get("mixed_precision", self.default_amp))),
                        use_compile=bool(req.get("use_compile", False)),
                    )
                    return {"status": "ok"}
                finally:
                    self._release_cuda_memory()

        return {"status": "error", "message": f"Unknown cmd: {cmd}"}

    def _serve_connection(self, conn: socket.socket) -> None:
        with self._activity_lock:
            self._active_requests += 1
            self._last_activity = time.monotonic()
        try:
            buf = bytearray()
            conn.settimeout(60.0)
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf.extend(chunk)
                if b"\n" in chunk:
                    break
            conn.settimeout(None)
            line = buf.decode("utf-8").strip()
            if not line:
                return
            req = json.loads(line)
            resp = self._execute_rpc(req)
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception as exc:
            try:
                err = {"status": "error", "message": f"{exc}\n{traceback.format_exc()}"}
                conn.sendall((json.dumps(err) + "\n").encode("utf-8"))
            except Exception:
                pass
        finally:
            with self._activity_lock:
                self._active_requests = max(0, self._active_requests - 1)
                self._last_activity = time.monotonic()
            try:
                conn.close()
            except Exception:
                pass

    def _watchdog_loop(self) -> None:
        while not self.stop_event.is_set():
            time.sleep(2.0)
            if self.parent_pid is not None and self.parent_pid > 1:
                if (not self.detached) and os.getppid() == 1:
                    self.request_stop()
                    return
                try:
                    os.kill(self.parent_pid, 0)
                except ProcessLookupError:
                    self.request_stop()
                    return
                except PermissionError:
                    pass
            if self.idle_timeout > 0.0:
                with self._activity_lock:
                    active = self._active_requests
                    idle = time.monotonic() - self._last_activity
                if active == 0 and idle >= self.idle_timeout:
                    self.request_stop()
                    return

    def request_stop(self) -> None:
        self.stop_event.set()
        self.barrier.abort_all("spIsoNet daemon stopped")
        if self.server_sock is not None:
            try:
                self.server_sock.close()
            except Exception:
                pass

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        if self.server_sock is not None:
            try:
                self.server_sock.close()
            except Exception:
                pass
            self.server_sock = None
        if self.socket_path:
            # Unlink only the listening socket. Preserve .lock (prevents startup lock-inode races
            # across concurrent peer clients), .log (preserves crash tracebacks), and sock_dir.
            if os.path.exists(self.socket_path):
                try:
                    os.unlink(self.socket_path)
                except OSError:
                    pass
        if self.shm_dir and os.path.isdir(self.shm_dir):
            shutil.rmtree(self.shm_dir, ignore_errors=True)

    def serve(self) -> None:
        atexit.register(self.cleanup)

        if (self.parent_pid is not None and self.parent_pid > 1) or self.idle_timeout > 0.0:
            wt = threading.Thread(target=self._watchdog_loop, daemon=True)
            wt.start()

        self._warmup()
        if self.stop_event.is_set():
            self.cleanup()
            return

        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

        sock_dir = os.path.dirname(os.path.abspath(self.socket_path))
        if sock_dir:
            os.makedirs(sock_dir, exist_ok=True)

        self.server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            self.server_sock.bind(self.socket_path)
        finally:
            os.umask(old_umask)
        os.chmod(self.socket_path, 0o600)
        self.server_sock.listen(64)
        self.server_sock.settimeout(0.5)

        executor = ThreadPoolExecutor(max_workers=8)
        try:
            while not self.stop_event.is_set():
                try:
                    conn, _ = self.server_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                executor.submit(self._serve_connection, conn)
        finally:
            self.stop_event.set()
            self.barrier.abort_all("spIsoNet daemon shutting down")
            executor.shutdown(wait=True)
            self.cleanup()


def send_daemon_request(socket_path: str, payload: dict, timeout: float = 14400.0) -> dict:
    """Send a single JSON-line RPC request to a running spIsoNet daemon."""
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(socket_path)
        sock.sendall(raw)
        buf = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if b"\n" in chunk:
                break
    line = buf.decode("utf-8").strip()
    if not line:
        raise RuntimeError(f"Empty response from spIsoNet daemon at {socket_path}")
    return json.loads(line)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser("Persistent RELION-5 Neon spIsoNet /dev/shm daemon")
    parser.add_argument("--socket", required=True, help="Unix domain socket path (e.g. /dev/shm/spisonet.sock)")
    parser.add_argument("--parent-pid", type=int, default=None, help="Parent RELION PID for watchdog")
    parser.add_argument("--gpu", "--gpuID", dest="gpu", type=str, default=None, help="GPU index (or -1 for CPU)")
    parser.add_argument(
        "--amp", dest="amp", action="store_true", default=True,
        help="Enable 11 GB-safe AMP by default on CUDA (BF16 on sm_80+, FP16+GradScaler on sm_75).",
    )
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable AMP (force FP32).")
    parser.add_argument("--idle-timeout", type=float, default=0.0, help="Optional idle auto-exit timeout in seconds (0=off)")
    parser.add_argument(
        "--no-pdeathsig", action="store_true", default=False,
        help="Disable PR_SET_PDEATHSIG (used when auto-spawned by transient wrapper anchored to --parent-pid).",
    )
    args, _ = parser.parse_known_args(argv)

    if not args.no_pdeathsig:
        _set_pdeathsig()

    device_str = _resolve_device(args.gpu)
    server = SpIsoNetDaemonServer(
        socket_path=args.socket,
        device_str=device_str,
        default_amp=args.amp,
        parent_pid=args.parent_pid,
        idle_timeout=args.idle_timeout,
        detached=args.no_pdeathsig,
    )

    def _handle_sig(signum, frame):
        already_stopping = server.stop_event.is_set()
        server.request_stop()
        if server.server_sock is None or already_stopping:
            server.cleanup()
            raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    server.serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
