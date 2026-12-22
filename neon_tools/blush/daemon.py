#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2023 3dem (upstream relion-blush) & 2026 RELION-5 Neon contributors
# See neon_tools/blush/LICENSE for full MIT license terms.
"""Persistent per-host multi-GPU Blush daemon communicating over a Unix domain socket."""

import argparse
import copy
import ctypes
import json
import os
import queue
import re
import shlex
import signal
import socket
import sys
import threading
import time
import traceback

import torch
from loguru import logger

sys.path.append(os.path.realpath(os.path.dirname(__file__)))
from relion_blush.command_line import build_arg_parser, run_blush_job
from relion_blush.util import (
    configure_torch_precision,
    install_and_load_model,
    load_input_data,
    load_shm_input_data,
    prepare_model_for_inference,
)


def _set_pdeathsig():
    """Ask the Linux kernel to send SIGTERM if our parent RELION process dies."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        except Exception:
            pass


def _resolve_devices(gpu_arg):
    """Resolve assigned GPU device list strictly adhering to RELION's --gpu specification."""
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return ["cpu"]

    device_count = torch.cuda.device_count()
    if gpu_arg is None or gpu_arg == "":
        return [f"cuda:{i}" for i in range(device_count)]

    numbers = re.findall(r"-?\d+", str(gpu_arg))
    devices = []
    seen = set()
    for n_str in numbers:
        n = int(n_str)
        if n < 0:
            return ["cpu"]
        if n < device_count and n not in seen:
            seen.add(n)
            devices.append(f"cuda:{n}")

    return devices if devices else ["cpu"]


class _ModelCache:
    """Thread-safe cache of CPU base models and per-device prepared models."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cpu_models = {}
        self._dev_models = {}

    def get_model(self, model_name, device_str, precision, do_compile, log_warn=None, precision_lock=None):
        req_prec = (precision or "fp32").strip().lower()
        dev_key = (model_name, device_str, req_prec, bool(do_compile))
        with self._lock:
            m = self._dev_models.get(dev_key)
            if m is not None:
                return m

            base = self._cpu_models.get(model_name)
            if base is None:
                base, _ = install_and_load_model(name=model_name, device="cpu", verbose=False)
                if base is None:
                    raise RuntimeError(f"Blush model '{model_name}' not found!")
                self._cpu_models[model_name] = base

            # Deep-copy weights onto target device so each GPU worker has independent parameters
            voxel_size = getattr(base, "voxel_size", None)
            block_size = getattr(base, "block_size", None)
            no_mask = getattr(base, "no_mask", None)
            cloned = copy.deepcopy(base)
            if voxel_size is not None:
                cloned.voxel_size = voxel_size
            if block_size is not None:
                cloned.block_size = block_size
            if no_mask is not None:
                cloned.no_mask = no_mask

        # Serialize global torch.backends.cudnn updates inside prepare_model_for_inference on cache miss
        if precision_lock is not None:
            with precision_lock:
                prepared = prepare_model_for_inference(
                    cloned,
                    device=torch.device(device_str),
                    precision=req_prec,
                    do_compile=do_compile,
                    logger_fn=log_warn,
                    model_name=model_name,
                )
        else:
            prepared = prepare_model_for_inference(
                cloned,
                device=torch.device(device_str),
                precision=req_prec,
                do_compile=do_compile,
                logger_fn=log_warn,
                model_name=model_name,
            )
        eff_prec = getattr(prepared, "_blush_eff_precision", req_prec)
        eff_key = (model_name, device_str, eff_prec, bool(do_compile))
        with self._lock:
            self._dev_models[dev_key] = prepared
            self._dev_models[eff_key] = prepared
        return prepared


def _parse_blush_args_allow_auto(tokens, non_exiting=False):
    """Parse Blush CLI args while preserving opt-in 'auto' precision for per-device resolution."""
    env_prec = (os.environ.get("RELION_BLUSH_PRECISION") or "").strip().lower()
    env_was_auto = (env_prec == "auto")
    cli_was_auto = False
    cli_set_prec = False
    norm_tokens = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--precision" and i + 1 < len(tokens):
            cli_set_prec = True
            val = tokens[i + 1].strip().lower()
            if val == "auto":
                cli_was_auto = True
                norm_tokens.extend(["--precision", "fp32"])
            else:
                cli_was_auto = False
                norm_tokens.extend([tok, tokens[i + 1]])
            i += 2
        elif tok.startswith("--precision="):
            cli_set_prec = True
            val = tok.split("=", 1)[1].strip().lower()
            if val == "auto":
                cli_was_auto = True
                norm_tokens.append("--precision=fp32")
            else:
                cli_was_auto = False
                norm_tokens.append(tok)
            i += 1
        else:
            norm_tokens.append(tok)
            i += 1

    # Temporarily mask RELION_BLUSH_PRECISION=auto only during build_arg_parser default construction
    if env_was_auto and not cli_set_prec:
        norm_tokens.extend(["--precision", "fp32"])
    parser = build_arg_parser(non_exiting=non_exiting)
    parsed, unknown = parser.parse_known_args(norm_tokens)
    if cli_was_auto or (env_was_auto and not cli_set_prec):
        parsed.precision = "auto"
    return parsed, unknown


class BlushDaemonServer:
    def __init__(self, socket_path, devices, default_args, parent_pid=None):
        self.socket_path = socket_path
        self.devices = devices
        self.default_args = default_args
        self.parent_pid = parent_pid
        self.model_cache = _ModelCache()
        self.job_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.server_sock = None
        self.workers = []
        self._precision_lock = threading.Lock()
        self._active_cudnn_mode = None

    def _ensure_torch_precision(self, req_precision):
        # Global cuDNN state in configure_torch_precision() only differs for fp32_strict vs default
        p = (req_precision or "fp32").strip().lower()
        cudnn_mode = "fp32_strict" if p == "fp32_strict" else "default"
        with self._precision_lock:
            if self._active_cudnn_mode != cudnn_mode:
                configure_torch_precision(p)
                self._active_cudnn_mode = cudnn_mode

    def _sync_cudnn_mode_after_prepare(self, eff_precision):
        p = (eff_precision or "fp32").strip().lower()
        cudnn_mode = "fp32_strict" if p == "fp32_strict" else "default"
        with self._precision_lock:
            self._active_cudnn_mode = cudnn_mode

    def _preload_default_models(self):
        """Warm-load and auto-microbenchmark the default model on all assigned devices so iteration 1 has zero latency."""
        if self.devices:
            self._ensure_torch_precision(self.default_args.precision)
        for dev_str in self.devices:
            if self.stop_event.is_set():
                return
            try:
                if dev_str.startswith("cuda"):
                    with torch.cuda.device(torch.device(dev_str)):
                        self.model_cache.get_model(
                            model_name=self.default_args.model_name,
                            device_str=dev_str,
                            precision=self.default_args.precision,
                            do_compile=self.default_args.compile,
                            precision_lock=self._precision_lock,
                        )
                        torch.cuda.empty_cache()
                else:
                    self.model_cache.get_model(
                        model_name=self.default_args.model_name,
                        device_str=dev_str,
                        precision=self.default_args.precision,
                        do_compile=self.default_args.compile,
                        precision_lock=self._precision_lock,
                    )
            except Exception:
                # Non-fatal; will retry on first actual job and report detailed error
                pass

    def _execute_request(self, req, device_str):
        args_str = req.get("args", "")
        raw_tokens = shlex.split(args_str) if args_str else []
        # Filter out --daemon / --socket / --parent-pid if ever forwarded; preserve opt-in 'auto' per device
        req_args, _ = _parse_blush_args_allow_auto(raw_tokens, non_exiting=True)

        cwd = req.get("cwd")

        def _resolve_rel(p):
            if p and cwd and not os.path.isabs(p):
                return os.path.join(cwd, p)
            return p

        if "shm_meta" in req and req["shm_meta"] is not None:
            shm_meta = dict(req["shm_meta"])
            shm_meta["output_path"] = _resolve_rel(shm_meta.get("output_path"))
            shm_meta["log_path"] = _resolve_rel(shm_meta.get("log_path"))
            data = load_shm_input_data(shm_meta)
        elif "star_file" in req and req["star_file"]:
            data = load_input_data(_resolve_rel(req["star_file"]))
            data["output_path"] = _resolve_rel(data.get("output_path"))
            data["log_path"] = _resolve_rel(data.get("log_path"))
            if req.get("shm_out_path"):
                data["shm_out_path"] = req["shm_out_path"]
                data["keep_files"] = False
        else:
            raise ValueError("Blush daemon request missing both 'shm_meta' and 'star_file'")

        # Ensure output directory exists for log file
        log_dir = os.path.dirname(os.path.abspath(data["log_path"]))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        my_tid = threading.get_ident()
        sink_id = logger.add(
            data["log_path"],
            level=10,
            enqueue=False,
            filter=lambda record, _tid=my_tid: record["thread"].id == _tid,
            diagnose=True,
            backtrace=True,
        )
        try:
            t0 = time.time()
            self._ensure_torch_precision(req_args.precision)
            model = self.model_cache.get_model(
                model_name=req_args.model_name,
                device_str=device_str,
                precision=req_args.precision,
                do_compile=req_args.compile,
                log_warn=logger.info,
                precision_lock=self._precision_lock,
            )
            eff_precision = getattr(model, "_blush_eff_precision", (req_args.precision or "fp32").strip().lower())
            self._sync_cudnn_mode_after_prepare(eff_precision)
            self._ensure_torch_precision(eff_precision)
            logger.info(f"ARGUMENTS (daemon on {device_str}, eff_precision={eff_precision}): {req_args}")
            logger.info(f"Loading model time {round(time.time() - t0, 2)} s")
            logger.info(f"Selected device: {device_str}")

            dev = torch.device(device_str)
            with torch.no_grad():
                run_blush_job(
                    data=data,
                    model=model,
                    device=dev,
                    strides=req_args.strides,
                    batch_size=req_args.batch_size,
                    debug=req_args.debug,
                    skip_spectral_trailing=req_args.skip_spectral_trailing,
                    precision=eff_precision,
                    cwd=cwd,
                )
        finally:
            logger.remove(sink_id)
            if device_str.startswith("cuda"):
                try:
                    with torch.cuda.device(torch.device(device_str)):
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def _worker_loop(self, device_str):
        if device_str.startswith("cuda"):
            try:
                torch.cuda.set_device(torch.device(device_str))
            except Exception:
                pass

        while not self.stop_event.is_set():
            try:
                item = self.job_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                self.job_queue.task_done()
                break

            conn, req = item
            resp = {"status": "error", "message": "Unexpected Blush worker termination"}
            try:
                self._execute_request(req, device_str)
                resp = {"status": "ok"}
            except (Exception, SystemExit) as e:
                resp = {"status": "error", "message": f"{e}\n{traceback.format_exc()}"}
            finally:
                try:
                    payload = (json.dumps(resp) + "\n").encode("utf-8")
                    conn.sendall(payload)
                except Exception:
                    pass
                try:
                    conn.close()
                except Exception:
                    pass
                self.job_queue.task_done()

    def _watchdog_loop(self):
        while not self.stop_event.is_set():
            time.sleep(2.0)
            if self.parent_pid is not None and self.parent_pid > 1:
                # Check if parent exited or was reparented to init (PID 1)
                if os.getppid() == 1:
                    self.request_stop()
                    return
                try:
                    os.kill(self.parent_pid, 0)
                except ProcessLookupError:
                    self.request_stop()
                    return
                except PermissionError:
                    pass

    def request_stop(self):
        self.stop_event.set()
        if self.server_sock is not None:
            try:
                self.server_sock.close()
            except Exception:
                pass

    def serve(self):
        logger.remove()

        # Start parent watchdog BEFORE model preload so early parent death aborts cleanly
        if self.parent_pid is not None and self.parent_pid > 1:
            wt = threading.Thread(target=self._watchdog_loop, daemon=True)
            wt.start()

        # Preload models before binding socket so connect() implies daemon is warm and ready
        self._preload_default_models()
        if self.stop_event.is_set():
            return

        if os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass

        sock_dir = os.path.dirname(self.socket_path)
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

        for dev_str in self.devices:
            t = threading.Thread(target=self._worker_loop, args=(dev_str,), daemon=True)
            t.start()
            self.workers.append(t)

        try:
            while not self.stop_event.is_set():
                try:
                    conn, _ = self.server_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                try:
                    buf = bytearray()
                    conn.settimeout(30.0)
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
                        conn.close()
                        continue
                    req = json.loads(line)
                    cmd = req.get("cmd", "run")
                    if cmd == "ping":
                        pong = json.dumps({"status": "ok", "num_workers": max(1, len(self.devices))}) + "\n"
                        conn.sendall(pong.encode("utf-8"))
                        conn.close()
                    elif cmd == "shutdown":
                        conn.sendall(b'{"status":"ok"}\n')
                        conn.close()
                        self.stop_event.set()
                        break
                    elif cmd == "run":
                        self.job_queue.put((conn, req))
                    else:
                        conn.sendall((json.dumps({"status": "error", "message": f"Unknown cmd: {cmd}"}) + "\n").encode("utf-8"))
                        conn.close()
                except Exception as e:
                    try:
                        conn.sendall((json.dumps({"status": "error", "message": str(e)}) + "\n").encode("utf-8"))
                    except Exception:
                        pass
                    try:
                        conn.close()
                    except Exception:
                        pass
        finally:
            self.stop_event.set()
            for _ in self.workers:
                self.job_queue.put(None)
            for t in self.workers:
                t.join(timeout=5.0)
            if self.server_sock is not None:
                try:
                    self.server_sock.close()
                except Exception:
                    pass
            if os.path.exists(self.socket_path):
                try:
                    os.unlink(self.socket_path)
                except OSError:
                    pass


def main(argv=None):
    _set_pdeathsig()

    daemon_parser = argparse.ArgumentParser("Persistent RELION Blush daemon", add_help=False)
    daemon_parser.add_argument("--socket", required=True, help="Unix domain socket path")
    daemon_parser.add_argument("--parent-pid", type=int, default=None, help="Parent RELION PID for watchdog")
    d_args, remaining = daemon_parser.parse_known_args(argv)

    blush_args, _ = _parse_blush_args_allow_auto(remaining, non_exiting=False)

    devices = _resolve_devices(blush_args.gpu)
    server = BlushDaemonServer(
        socket_path=d_args.socket,
        devices=devices,
        default_args=blush_args,
        parent_pid=d_args.parent_pid,
    )

    def _handle_sig(signum, frame):
        already_stopping = server.stop_event.is_set()
        server.request_stop()
        if server.server_sock is None or already_stopping:
            raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    server.serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
