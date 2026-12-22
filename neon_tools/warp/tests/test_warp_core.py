# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Wave 1 unit tests for neon_tools/warp core (STAR, Polishing metadata, XML, env_probe, perf_io)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from warp.env_probe import GpuDeviceInfo, choose_safe_perdevice, probe_warp_environment
from warp.perf_io import local_task_dir, verify_mrcs_integrity
from warp.star_io import (
    StarBlock,
    make_default_optics_block,
    read_star_blocks,
    strip_job_prefix,
    write_job_exit_marker,
    write_output_nodes_star,
    write_polishing_micrograph_star,
    write_star_blocks,
)
from warp.xml_bridge import (
    build_worker2_task_item,
    read_warp_movie_xml,
    update_warp_xml_ctf,
    worker_cmd_load_boxnet,
    worker_cmd_load_gain_ref,
    worker_cmd_load_stack,
    worker_cmd_wait_async,
    write_minimal_warp_movie_xml,
)


class TestWarpCore(unittest.TestCase):
    def test_cli_version_fast_startup_and_locale_immunity(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        env["LC_ALL"] = "sv_SE.UTF-8"
        t0 = time.monotonic()
        proc = subprocess.run(
            [sys.executable, "-m", "warp", "--version"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        dt = time.monotonic() - t0
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("relion_warp", proc.stdout)
        self.assertLess(dt, 1.0)

    def test_star_roundtrip_and_multi_optics_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            star_path = Path(td) / "particles.star"
            opt = make_default_optics_block(
                pixel_size=1.244835,
                original_pixel_size=0.885,
                voltage=200.0,
                cs=1.4,
                amplitude_contrast=0.1,
                image_size=256,
                micrograph_pixel_size=0.885,
                is_particles=True,
                mtf_file="mtf_k2_200kV.star",
            )
            parts = StarBlock(
                name="particles",
                columns=[
                    "_rlnCoordinateX",
                    "_rlnCoordinateY",
                    "_rlnMicrographName",
                    "_rlnImageName",
                    "_rlnOpticsGroup",
                    "_rlnRandomSubset",
                    "_rlnDefocusU",
                    "_rlnDefocusV",
                    "_rlnDefocusAngle",
                ],
                rows=[
                    {
                        "_rlnCoordinateX": "1024.5",
                        "_rlnCoordinateY": "2048.25",
                        "_rlnMicrographName": "MotionCorr/job002/Movies/mic01.mrc",
                        "_rlnImageName": "000001@Extract/job005/Particles/mic01.mrcs",
                        "_rlnOpticsGroup": "1",
                        "_rlnRandomSubset": "2",
                        "_rlnDefocusU": "15234.5",
                        "_rlnDefocusV": "14980.1",
                        "_rlnDefocusAngle": "42.3",
                    }
                ],
            )
            write_star_blocks(star_path, [opt, parts])
            blocks = read_star_blocks(star_path)
            self.assertIn("optics", blocks)
            self.assertIn("particles", blocks)
            o0 = blocks["optics"].rows[0]
            self.assertEqual(o0["_rlnCtfDataAreCtfPremultiplied"], "0")
            self.assertEqual(o0["_rlnImageSize"], "256")
            self.assertEqual(o0["_rlnMtfFileName"], "mtf_k2_200kV.star")
            p0 = blocks["particles"].rows[0]
            self.assertEqual(p0["_rlnRandomSubset"], "2")
            self.assertEqual(strip_job_prefix(p0["_rlnMicrographName"]), "Movies/mic01.mrc")

    def test_polishing_micrograph_star_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            meta_star = Path(td) / "Movies" / "mic01.star"
            write_polishing_micrograph_star(
                meta_star,
                width=3710,
                height=3838,
                n_frames=24,
                movie_name="Movies/mic01.tiff",
                gain_name="Movies/gain.mrc",
                binning=1.0,
                original_pixel_size=0.885,
                dose_rate=1.277,
                pre_exposure=0.0,
                voltage=200.0,
                start_frame=1,
                global_shifts_px=[(1.5, -0.5), (2.0, -0.2), (2.5, 0.3)],
            )
            blocks = read_star_blocks(meta_star)
            self.assertTrue(blocks["general"].is_list)
            self.assertEqual(blocks["general"].kv["_rlnImageSizeX"], "3710")
            self.assertEqual(blocks["general"].kv["_rlnImageSizeZ"], "24")
            self.assertEqual(blocks["general"].kv["_rlnMicrographGainName"], "Movies/gain.mrc")
            self.assertEqual(blocks["general"].kv["_rlnMicrographMotionModelVersion"], "0")
            # Frame 1 must be zeroed in RELION convention
            g_rows = blocks["global_shift"].rows
            self.assertEqual(len(g_rows), 24)
            self.assertEqual(g_rows[0]["_rlnMicrographFrameNumber"], "1")
            self.assertAlmostEqual(float(g_rows[0]["_rlnMicrographShiftX"]), 0.0, places=5)
            self.assertAlmostEqual(float(g_rows[0]["_rlnMicrographShiftY"]), 0.0, places=5)
            self.assertAlmostEqual(float(g_rows[1]["_rlnMicrographShiftX"]), 0.5, places=5)
            self.assertAlmostEqual(float(g_rows[1]["_rlnMicrographShiftY"]), 0.3, places=5)
            self.assertIn("hot_pixels", blocks)

    def test_warp_xml_bridge_and_masked_ctf_update(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xml_path = Path(td) / "mic01.xml"
            write_minimal_warp_movie_xml(
                xml_path,
                pixel_size=0.885,
                voltage_kv=200.0,
                cs_mm=1.4,
                amplitude_contrast=0.1,
                defocus_um=1.60,
                defocus_delta_um=0.04,
                defocus_angle_deg=35.0,
                ctf_resolution_angst=3.8,
                mask_percentage=12.5,
            )
            meta = read_warp_movie_xml(xml_path)
            self.assertAlmostEqual(meta.defocus_u_angst, 16200.0, places=1)
            self.assertAlmostEqual(meta.defocus_v_angst, 15800.0, places=1)
            self.assertAlmostEqual(meta.mask_percentage, 12.5, places=2)
            self.assertFalse(meta.masked_ctf_applied)

            update_warp_xml_ctf(
                xml_path,
                defocus_u_angst=15400.0,
                defocus_v_angst=15000.0,
                defocus_angle_deg=22.0,
                ctf_resolution_angst=3.2,
                masked_ctf_applied=True,
            )
            meta2 = read_warp_movie_xml(xml_path)
            self.assertTrue(meta2.masked_ctf_applied)
            self.assertAlmostEqual(meta2.defocus_u_angst, 15400.0, places=1)
            self.assertAlmostEqual(meta2.defocus_v_angst, 15000.0, places=1)
            self.assertAlmostEqual(meta2.ctf_resolution_angst, 3.2, places=2)

    def test_worker2_task_item_serialization(self) -> None:
        task = build_worker2_task_item(
            task_id="0000001-preprocess-mic01",
            init_commands=[
                worker_cmd_load_gain_ref("gain.mrc"),
                worker_cmd_load_boxnet("BoxNet.pt", 512, 1),
            ],
            main_commands=[
                worker_cmd_load_stack("mic01.tiff", 1.0, -40),
                worker_cmd_wait_async(),
            ],
        )
        self.assertEqual(len(task["InitFingerprint"]), 64)
        self.assertEqual(task["Init"][0]["Name"], "LoadGainRef")
        self.assertEqual(task["Main"][0]["Content"][0], "System.String, System.Private.CoreLib")
        # Round-trip valid JSON
        parsed = json.loads(json.dumps(task))
        self.assertEqual(parsed["TaskId"], "0000001-preprocess-mic01")

    def test_vram_aware_perdevice_sizing(self) -> None:
        small_hetero = [
            GpuDeviceInfo(0, 0, "RTX 3080 Ti", 12288, 11800),
            GpuDeviceInfo(1, 1, "RTX 2080 Ti", 11264, 10800),
        ]
        large_pair = [
            GpuDeviceInfo(0, 0, "RTX 4090", 24564, 23500),
            GpuDeviceInfo(1, 1, "RTX 4090", 24564, 23500),
        ]
        self.assertEqual(choose_safe_perdevice(small_hetero, 24, "motion_ctf"), 1)
        self.assertEqual(choose_safe_perdevice(small_hetero, 24, "boxnet"), 2)
        self.assertEqual(choose_safe_perdevice(large_pair, 24, "motion_ctf"), 2)
        self.assertEqual(choose_safe_perdevice(large_pair, 2, "motion_ctf"), 1)
        self.assertEqual(choose_safe_perdevice(large_pair, 24, "motion_ctf", requested=3), 3)

    def test_local_task_dir_and_mrcs_integrity_and_markers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with local_task_dir(explicit_scratch=td) as qdir:
                self.assertTrue(qdir.is_dir())
                self.assertEqual(qdir.stat().st_mode & 0o777, 0o700)
            self.assertFalse(qdir.exists())

            # Test exit markers & output nodes
            write_output_nodes_star(td, [("MotionCorr/job002/corrected_micrographs.star", "MicrographGroupMetadata.star.relion.motioncorr")])
            write_job_exit_marker(td, True)
            self.assertTrue((Path(td) / "RELION_JOB_EXIT_SUCCESS").is_file())
            self.assertFalse((Path(td) / "RELION_JOB_EXIT_FAILURE").is_file())
            write_job_exit_marker(td, False)
            self.assertTrue((Path(td) / "RELION_JOB_EXIT_FAILURE").is_file())
            self.assertFalse((Path(td) / "RELION_JOB_EXIT_SUCCESS").is_file())
            write_job_exit_marker(td, False, aborted=True)
            self.assertTrue((Path(td) / "RELION_JOB_EXIT_ABORTED").is_file())
            self.assertFalse((Path(td) / "RELION_JOB_EXIT_FAILURE").is_file())
            self.assertFalse((Path(td) / "RELION_JOB_EXIT_SUCCESS").is_file())

            # Test MRCS integrity check catches truncation
            mrcs = Path(td) / "test.mrcs"
            import numpy as np

            hdr = np.zeros(256, dtype=np.int32)
            hdr[0], hdr[1], hdr[2], hdr[3] = 64, 64, 3, 12  # float16
            mrcs.write_bytes(hdr.tobytes() + b"\x00" * (64 * 64 * 3 * 2))
            ok, reason = verify_mrcs_integrity(mrcs, expected_particles=3, expected_box=64)
            self.assertTrue(ok, reason)
            ok_bad, _ = verify_mrcs_integrity(mrcs, expected_particles=4, expected_box=64)
            self.assertFalse(ok_bad)

    def test_abort_checked_subprocess_kills_process_group_and_progress_aborts(self) -> None:
        import os
        import sys
        import threading
        import time
        from warp.perf_io import JobAbortedError, ProgressReporter, run_subprocess_checked, set_abort_check_dir

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            pid_file = tdir / "grandchild.pid"
            # Spawn a child shell that spawns a background grandchild sleep and records its PID
            child_cmd = [
                "bash",
                "-c",
                f"sleep 30 & echo $! > {pid_file}; wait",
            ]

            def _trigger_abort() -> None:
                deadline = time.monotonic() + 3.0
                while not pid_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                (tdir / "RELION_JOB_ABORT_NOW").write_text("abort\n")

            th = threading.Thread(target=_trigger_abort, daemon=True)
            th.start()
            set_abort_check_dir(tdir)
            try:
                with self.assertRaises(JobAbortedError):
                    run_subprocess_checked(child_cmd, poll_interval_s=0.1)
                # Confirm grandchild process was terminated cleanly with the process group!
                if pid_file.is_file():
                    gpid = int(pid_file.read_text().strip())
                    time.sleep(0.2)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(gpid, 0)
                # ProgressReporter also raises JobAbortedError immediately
                prog = ProgressReporter("test", 10)
                with self.assertRaises(JobAbortedError):
                    prog.update(1)
            finally:
                set_abort_check_dir(None)
                th.join(timeout=2.0)

    def test_autopick_manual_continue_symlinks(self) -> None:
        from warp.boxnet_mask import _write_autopick_outputs

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "AutoPick" / "job004"
            mic_rows = [{"_rlnMicrographName": "MotionCorr/job002/Movies/mic01.mrc"}]
            coords = {"mic01": [(100.0, 200.0, 0.95)]}
            ap_star, counts = _write_autopick_outputs(
                out_dir,
                mic_rows,
                coords,
                coords_subdir="coords",
                autopick_star_name="autopick.star",
                project_root=Path(td),
                create_manual_links=True,
            )
            self.assertEqual(counts, [1])
            self.assertTrue(ap_star.is_file())
            self.assertTrue((out_dir / "coords" / "mic01_autopick.star").is_file())
            manual_path = out_dir / "Movies" / "mic01_autopick.star"
            self.assertTrue(manual_path.is_symlink())
            self.assertEqual(manual_path.resolve(), (out_dir / "coords" / "mic01_autopick.star").resolve())

    def test_probe_command_json_cpu_safe(self) -> None:
        caps = probe_warp_environment(explicit_bin="/nonexistent/WarpTools")
        self.assertIsNone(caps.warp_tools)
        self.assertGreater(len(caps.warnings), 0)


if __name__ == "__main__":
    unittest.main()
