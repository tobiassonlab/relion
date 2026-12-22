# -*- coding: utf-8 -*-
"""Comprehensive unit, mathematical invariant, and parity test suite for ``neon_diag``.

Run via:
    PYTHONPATH=relion/neon_tools python -m unittest neon_diag.tests.test_neon_diag -v

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest

import mrcfile
import numpy as np
from scipy.spatial.transform import Rotation

from neon_diag import __version__
from neon_diag._device import resolve_device
from neon_diag.cmd_class3d import compute_skip_align_ess_bounds
from neon_diag.cmd_ctf import fit_huber_plane_2d
from neon_diag.cmd_orient import rebalance_friedel_asu
from neon_diag.fsc3d import compute_3dfsc, compute_sphericity_spherical_surface
from neon_diag.geometry import (
    assign_to_asu_bins,
    euler_to_matrices,
    euler_to_vectors,
    fibonacci_asu_bins,
    fibonacci_hemisphere,
    fibonacci_sphere,
    fold_to_friedel_asu,
    friedel_group_matrices,
    point_group_matrices,
    vectors_to_euler,
)
from neon_diag.gmm import _solve_bayes_boundary, fit_gmm_1d
from neon_diag.io_star import (
    cs_pose_to_vectors,
    inspect_star_blocks,
    read_cs,
    read_star_kv,
    read_star_table,
    write_cs_subset,
    write_star_subset,
)
from neon_diag.scf import compute_scf, run_tilt_simulation, scf_metrics_from_counts


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestCLIStartup(unittest.TestCase):
    """Verify fast lazy-dispatch CLI startup (< 150 ms) and --version."""

    def test_version_startup_fast(self):
        pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = os.environ.copy()
        env["PYTHONPATH"] = pkg_root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        # Warm filesystem page cache once, then measure
        subprocess.run(
            [sys.executable, "-m", "neon_diag", "--version"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "neon_diag", "--version"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIn(__version__, proc.stdout)
        self.assertLess(dt_ms, 150.0, f"CLI --version startup took {dt_ms:.1f} ms (limit 150 ms)")


class TestIOStarAndCS(unittest.TestCase):
    """Streaming STAR I/O, lossless byte-preserving subsetting, and .cs/Rodrigues parity."""

    def test_star_read_and_lossless_byte_identity(self):
        star_text = (
            "\n# version 50001\n\n"
            "data_optics\n\n"
            "loop_\n"
            "_rlnVoltage #1\n"
            "_rlnImagePixelSize #2\n"
            "_rlnOpticsGroup #3\n"
            "_rlnOddZernike #4\n"
            "  300.000000   1.015200   1   [0.141975,-0.168840,0,0,0.567825]\n"
            "  300.000000   1.015200   2   [-0.060022,0.186210,0.062,0,0.874431]\n"
            "\n# version 50001\n\n"
            "data_particles\n\n"
            "loop_\n"
            "_rlnImageName #1\n"
            "_rlnAngleRot #2\n"
            "_rlnAngleTilt #3\n"
            "_rlnCtfScalefactor #4\n"
            "_rlnOpticsGroup #5\n"
            "000001@p.mrcs   10.500000   45.250000   0.950000   1\n"
            "000002@p.mrcs  -20.000000  120.000000   0.200000   2\n"
            "000003@p.mrcs  170.000000   80.000000   1.100000   1\n"
            "\n"
        )
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.star")
            dst_all = os.path.join(td, "all.star")
            dst_sub = os.path.join(td, "sub.star")
            with open(src, "wb") as fh:
                fh.write(star_text.encode("utf-8"))

            blocks = inspect_star_blocks(src)
            self.assertEqual([b.name for b in blocks], ["data_optics", "data_particles"])

            opt = read_star_table(src, "data_optics")
            self.assertEqual(opt.row_count, 2)
            self.assertEqual(opt["_rlnOddZernike"][0], "[0.141975,-0.168840,0,0,0.567825]")

            part = read_star_table(
                src,
                "data_particles",
                columns=("_rlnAngleRot", "_rlnCtfScalefactor", "_rlnOpticsGroup"),
                float_columns=("_rlnAngleRot", "_rlnCtfScalefactor"),
                int_columns=("_rlnOpticsGroup",),
            )
            self.assertEqual(part.row_count, 3)
            self.assertEqual(set(part.columns), {"_rlnAngleRot", "_rlnCtfScalefactor", "_rlnOpticsGroup"})
            np.testing.assert_allclose(part["_rlnCtfScalefactor"], [0.95, 0.20, 1.10])
            np.testing.assert_array_equal(part["_rlnOpticsGroup"], [1, 2, 1])

            # All-True keep_mask MUST be SHA-256 bit-for-bit identical
            n_kept = write_star_subset(src, dst_all, np.array([True, True, True]))
            self.assertEqual(n_kept, 3)
            self.assertEqual(_sha256(src), _sha256(dst_all))

            # Partial subset preserves # version 50001 and data_optics verbatim
            n_sub = write_star_subset(src, dst_sub, np.array([True, False, True]))
            self.assertEqual(n_sub, 2)
            with open(dst_sub, "r", encoding="utf-8") as fh:
                sub_txt = fh.read()
            self.assertIn("# version 50001", sub_txt)
            self.assertIn("[0.141975,-0.168840,0,0,0.567825]", sub_txt)
            self.assertNotIn("000002@p.mrcs", sub_txt)
            self.assertIn("000003@p.mrcs", sub_txt)

    def test_star_kv_with_empty_quotes(self):
        kv_text = (
            "\n# version 50001\n\n"
            "data_optimiser_general\n\n"
            "_rlnDoSkipAlign 1\n"
            '_rlnSgdStepsizeScheme ""\n'
            "_rlnTau2FudgeArg 8.000000\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "opt.star")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(kv_text)
            kv = read_star_kv(p, "data_optimiser_general")
            self.assertEqual(kv["_rlnDoSkipAlign"], "1")
            self.assertEqual(kv["_rlnSgdStepsizeScheme"], "")
            self.assertEqual(kv["_rlnTau2FudgeArg"], "8.000000")

    def test_cs_subset_and_shuffled_passthrough_uid_alignment(self):
        dt_main = np.dtype([("uid", "<u8"), ("alignments3D/alpha", "<f4")])
        dt_pt = np.dtype([("uid", "<u8"), ("location/micrograph_uid", "<u8")])
        main = np.zeros(6, dtype=dt_main)
        main["uid"] = [101, 102, 103, 104, 105, 106]
        main["alignments3D/alpha"] = [0.1, 0.9, 0.2, 1.1, 0.3, 1.2]

        # Shuffled superset passthrough
        pt = np.zeros(8, dtype=dt_pt)
        pt["uid"] = [999, 106, 104, 102, 888, 101, 105, 103]
        pt["location/micrograph_uid"] = [0, 60, 40, 20, 0, 10, 50, 30]

        with tempfile.TemporaryDirectory() as td:
            p_main = os.path.join(td, "particles.cs")
            p_pt = os.path.join(td, "passthrough.cs")
            p_out = os.path.join(td, "out.cs")
            p_pt_out = os.path.join(td, "out_pt.cs")
            with open(p_main, "wb") as fh:
                np.save(fh, main, allow_pickle=False)
            with open(p_pt, "wb") as fh:
                np.save(fh, pt, allow_pickle=False)

            keep = main["alignments3D/alpha"] >= 0.5
            n_k, n_pt = write_cs_subset(p_main, p_out, keep, p_pt, p_pt_out)
            self.assertEqual(n_k, 3)
            self.assertEqual(n_pt, 3)
            self.assertTrue(os.path.isfile(p_out))
            self.assertFalse(os.path.exists(p_out + ".npy"))

            sub_m = read_cs(p_out)
            sub_pt = read_cs(p_pt_out)
            np.testing.assert_array_equal(sub_m["uid"], [102, 104, 106])
            np.testing.assert_array_equal(sub_pt["uid"], [102, 104, 106])
            np.testing.assert_array_equal(sub_pt["location/micrograph_uid"], [20, 40, 60])

    def test_cs_rodrigues_viewing_vector_exact_and_pyem_parity(self):
        rng = np.random.default_rng(1234)
        # Include zero vector, near-zero, pi rotation, and 500 random axis-angle poses
        poses = rng.normal(size=(500, 3))
        poses[0] = [0.0, 0.0, 0.0]
        poses[1] = [1e-14, -1e-14, 0.0]
        poses[2] = [math.pi, 0.0, 0.0]
        poses[3] = [0.0, 0.5 * math.pi, 0.0]

        vecs = cs_pose_to_vectors(poses)
        # Compare against exact SciPy Rotation.from_rotvec(e).as_matrix() @ e_z
        ez = np.array([0.0, 0.0, 1.0])
        expected = Rotation.from_rotvec(poses).as_matrix() @ ez
        np.testing.assert_allclose(vecs, expected, atol=1e-12)

        # Optional parity check against pyem if NEON_TEST_PYEM_DIR is provided (black-box import only)
        pyem_dir = os.environ.get("NEON_TEST_PYEM_DIR", "")
        if pyem_dir and os.path.isdir(pyem_dir):
            if pyem_dir not in sys.path:
                sys.path.insert(0, pyem_dir)
            try:
                from pyem.geom import expmap, rot2euler  # type: ignore

                for k in range(25):
                    r_mat = expmap(poses[k])
                    # pyem converts CryoSPARC pose via expmap -> rot2euler -> RELION degrees
                    eul = np.asarray(rot2euler(r_mat)).reshape(-1)
                    rot_r, tilt_r = float(eul[0]), float(eul[1])
                    v_pyem = euler_to_vectors(np.rad2deg(rot_r), np.rad2deg(tilt_r))
                    np.testing.assert_allclose(vecs[k], v_pyem, atol=1e-6)
            except ImportError:
                pass


class TestGeometry(unittest.TestCase):
    """RELION Euler conventions, exact point groups C/D/T/O/I, and Friedel ASU folding."""

    def test_euler_vector_roundtrip_and_matrix_consistency(self):
        rng = np.random.default_rng(7)
        rot = rng.uniform(-180.0, 180.0, size=200)
        tilt = rng.uniform(0.5, 179.5, size=200)
        psi = rng.uniform(-180.0, 180.0, size=200)

        vecs = euler_to_vectors(rot, tilt)
        mats = euler_to_matrices(rot, tilt, psi)
        # 3rd row of RELION Euler matrix equals Euler_angles2direction
        np.testing.assert_allclose(mats[:, 2, :], vecs, atol=1e-12)
        rot2, tilt2 = vectors_to_euler(vecs)
        np.testing.assert_allclose(rot2, rot, atol=1e-10)
        np.testing.assert_allclose(tilt2, tilt, atol=1e-10)

    def test_point_group_orders_closure_and_relion_axes(self):
        expected_orders = {
            "C1": 1,
            "C2": 2,
            "C3": 3,
            "C7": 7,
            "D1": 2,
            "D2": 4,
            "D3": 6,
            "D6": 12,
            "T": 12,
            "O": 24,
            "I": 60,
            "I1": 60,
            "I2": 60,
            "I3": 60,
            "I4": 60,
            "CI": 2,
            "CS": 2,
            "D3H": 12,
            "OH": 48,
            "IH": 120,
        }
        chiral = {"C1", "C2", "C3", "C7", "D1", "D2", "D3", "D6", "T", "O", "I", "I1", "I2", "I3", "I4"}
        eye3 = np.eye(3)

        for sym, order in expected_orders.items():
            G = point_group_matrices(sym)
            self.assertEqual(G.shape, (order, 3, 3), f"Wrong order for {sym}")
            # Orthogonality & determinant
            for m in G:
                np.testing.assert_allclose(m.T @ m, eye3, atol=1e-10)
                det = float(np.linalg.det(m))
                if sym in chiral:
                    self.assertAlmostEqual(det, 1.0, places=10)
                else:
                    self.assertAlmostEqual(abs(det), 1.0, places=10)

        # Verify RELION axis conventions:
        # D2: 2-fold on X -> diag(1, -1, -1) must be in D2
        G_d2 = point_group_matrices("D2")
        self.assertTrue(any(np.allclose(m, np.diag([1.0, -1.0, -1.0]), atol=1e-10) for m in G_d2))
        # I2: 2-fold on Z -> diag(-1, -1, 1) must be in I2
        G_i2 = point_group_matrices("I2")
        self.assertTrue(any(np.allclose(m, np.diag([-1.0, -1.0, 1.0]), atol=1e-10) for m in G_i2))
        # I3: 5-fold on Z -> Rz(2*pi/5) must be in I3
        G_i3 = point_group_matrices("I3")
        c5, s5 = math.cos(2 * math.pi / 5), math.sin(2 * math.pi / 5)
        rz5 = np.array([[c5, -s5, 0], [s5, c5, 0], [0, 0, 1]])
        self.assertTrue(any(np.allclose(m, rz5, atol=1e-7) for m in G_i3))

    def test_friedel_asu_folding_and_bin_assignment_invariance(self):
        rng = np.random.default_rng(99)
        raw = rng.normal(size=(50, 3))
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)

        for sym in ("C1", "C3", "D2", "D3", "T", "O", "I2"):
            G_tilde = friedel_group_matrices(sym)
            folded_ref = fold_to_friedel_asu(raw, sym)
            bins = fibonacci_asu_bins(40, sym)
            ids_ref = assign_to_asu_bins(raw, bins, sym)
            # Test 6 random symmetry+Friedel operations from G x {+-I}
            for k in rng.choice(G_tilde.shape[0], size=min(6, G_tilde.shape[0]), replace=False):
                R = G_tilde[k]
                transformed = raw @ R.T
                folded_t = fold_to_friedel_asu(transformed, sym)
                np.testing.assert_allclose(folded_t, folded_ref, atol=1e-9, err_msg=f"Fold failed for {sym}")
                ids_t = assign_to_asu_bins(transformed, bins, sym)
                np.testing.assert_array_equal(ids_t, ids_ref, err_msg=f"Bin invariance failed for {sym}")


class TestSCF(unittest.TestCase):
    """Analytic SCF* bounds (q > 0 strictly <= 1), theoretical constants, symmetry & GPU/CPU parity."""

    def test_analytic_q_gt_0_strictly_le_1(self):
        # 50% unsampled (q=0.5, p=0.5), 50% constant S_j = 10:
        # S_bar_+ = 10, <S^-1>_+ = 0.1 -> SCF_+ = 1.0 (NOT 2.0!)
        # SCF* = (1 + (0.5/0.5)*10)^-1 = 1/11
        # SCF*_BL = (1 + (0.5/0.5)*5)^-1 = 1/6
        counts = np.array([0] * 500 + [10] * 500, dtype=np.int64)
        m = scf_metrics_from_counts(counts)
        self.assertAlmostEqual(m["scf_plus"], 1.0, places=12)
        self.assertAlmostEqual(m["scf_star"], 1.0 / 11.0, places=12)
        self.assertAlmostEqual(m["scf_star_bl"], 1.0 / 6.0, places=12)
        self.assertLessEqual(m["scf_plus"], 1.0)
        self.assertLessEqual(m["scf_star"], 1.0)
        self.assertLessEqual(m["scf_star_bl"], 1.0)
        self.assertLess(m["scf_star"], m["scf_star_bl"])

        # Varying positive counts with q > 0
        counts2 = np.array([0] * 300 + [1] * 200 + [50] * 500, dtype=np.int64)
        m2 = scf_metrics_from_counts(counts2)
        self.assertGreater(m2["scf_star"], 0.0)
        self.assertLess(m2["scf_star"], m2["scf_star_bl"])
        self.assertLess(m2["scf_star_bl"], m2["scf_plus"])
        self.assertLessEqual(m2["scf_plus"], 1.0)

    def test_uniform_equatorial_and_pole_with_tilt_and_symmetry(self):
        ctx_cpu = resolve_device("cpu")

        # 1. Uniform sphere -> SCF* ~ 1.0, q = 0
        v_unif = fibonacci_sphere(10000)
        res_u = compute_scf(v_unif, ctx_cpu, symmetry="C1", scf_n=10000, fourier_radius=23.0)
        self.assertEqual(res_u.q_unsampled, 0.0)
        self.assertGreater(res_u.scf_star, 0.99)
        self.assertLessEqual(res_u.scf_star, 1.0)

        # 2. Equatorial ring (uniform side views) -> analytic Baldwin & Lyumkis constant 8/pi^2 = 0.8106
        phi = np.linspace(0.0, 2.0 * math.pi, 10000, endpoint=False)
        v_eq = np.stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)), axis=1)
        res_eq = compute_scf(v_eq, ctx_cpu, symmetry="C1", scf_n=10000, fourier_radius=23.0)
        self.assertEqual(res_eq.q_unsampled, 0.0)
        self.assertAlmostEqual(res_eq.scf_star, 8.0 / (math.pi ** 2), delta=0.025)

        # 3. Single pole preferred orientation -> q > 0, SCF* << 0.1, strictly in (0, 1]
        v_pole = np.tile(np.array([[0.0, 0.0, 1.0]]), (2000, 1))
        res_p = compute_scf(v_pole, ctx_cpu, symmetry="C1", scf_n=0, fourier_radius=23.0)
        self.assertGreater(res_p.q_unsampled, 0.9)
        self.assertGreater(res_p.scf_star, 0.0)
        self.assertLess(res_p.scf_star, 0.05)
        self.assertTrue(len(res_p.warnings) >= 1, "Expected warning for --scf-n 0 with q > 0")

        # Tilt simulation recovers SCF* dramatically
        tilts = run_tilt_simulation(v_pole, [0.0, 40.0], ctx_cpu, scf_n=2000, fourier_radius=23.0)
        self.assertGreater(tilts[1]["pure_tilt_scf_star"], tilts[0]["pure_tilt_scf_star"] * 5.0)

        # High symmetry (I) dramatically improves coverage of a narrow cone
        rng = np.random.default_rng(11)
        v_cone = np.column_stack((0.15 * rng.normal(size=1000), 0.15 * rng.normal(size=1000), np.ones(1000)))
        v_cone /= np.linalg.norm(v_cone, axis=1, keepdims=True)
        res_c1 = compute_scf(v_cone, ctx_cpu, symmetry="C1", scf_n=1000)
        res_i = compute_scf(v_cone, ctx_cpu, symmetry="I2", scf_n=1000)
        self.assertGreater(res_i.scf_star, res_c1.scf_star + 0.3)

        # GPU == CPU exact count parity when CUDA is available
        ctx_auto = resolve_device("auto", gpu_id=0)
        if ctx_auto.backend == "torch-cuda":
            res_gpu = compute_scf(v_cone, ctx_auto, symmetry="D3", scf_n=1000)
            res_cpu = compute_scf(v_cone, ctx_cpu, symmetry="D3", scf_n=1000)
            np.testing.assert_array_equal(res_gpu.sampling_counts, res_cpu.sampling_counts)
            self.assertAlmostEqual(res_gpu.scf_star, res_cpu.scf_star, places=12)


class TestGMM(unittest.TestCase):
    """1D EM-GMM bimodality recovery, log-scale validation, and edge-case guards."""

    def test_bimodal_linear_and_log_scale(self):
        rng = np.random.default_rng(42)
        # Clean bimodal linear mixture
        x_lin = np.concatenate([rng.normal(0.25, 0.08, 3000), rng.normal(1.05, 0.14, 7000)])
        res = fit_gmm_1d(x_lin, log_scale=False)
        self.assertTrue(res.is_bimodal)
        self.assertGreater(res.delta_bic, 500.0)
        self.assertGreater(res.ashman_d, 4.0)
        self.assertAlmostEqual(res.means_z[0], 0.25, delta=0.02)
        self.assertAlmostEqual(res.means_z[1], 1.05, delta=0.02)
        self.assertIsNotNone(res.boundary)
        self.assertGreater(res.boundary, 0.40)
        self.assertLess(res.boundary, 0.70)

        # Clean bimodal log-normal mixture
        x_log = np.concatenate(
            [np.exp(rng.normal(math.log(0.2), 0.2, 2500)), np.exp(rng.normal(math.log(1.2), 0.2, 7500))]
        )
        res_l = fit_gmm_1d(x_log, log_scale=True)
        self.assertTrue(res_l.is_bimodal)
        self.assertIsNotNone(res_l.boundary)
        self.assertGreater(res_l.boundary, 0.30)
        self.assertLess(res_l.boundary, 0.70)

    def test_unimodal_and_edge_cases(self):
        rng = np.random.default_rng(123)
        # Pure unimodal Gaussian -> must NOT declare bimodal
        x_uni = rng.normal(1.0, 0.15, 5000)
        res_u = fit_gmm_1d(x_uni, log_scale=False)
        self.assertFalse(res_u.is_bimodal)

        # Constant array guard -> clean unimodal, no NaN
        res_c = fit_gmm_1d(np.ones(1000))
        self.assertFalse(res_c.is_bimodal)
        self.assertIn("constant_or_insufficient_data", res_c.unimodal_reasons)

        # --log-scale rejects x <= 0
        with self.assertRaises(ValueError):
            fit_gmm_1d(np.array([1.0, 0.5, 0.0, 1.2]), log_scale=True)

        # Exact linear fallback when var0 == var1 (a == 0)
        has_b, bz = _solve_bayes_boundary(0.5, 0.5, 0.0, 2.0, 0.25, 0.25, 1.0)
        self.assertTrue(has_b)
        self.assertAlmostEqual(bz, 1.0, places=12)

        # No-root-in-(mu0, mu1) guard when component 1 completely dominates component 0
        has_b2, bz2 = _solve_bayes_boundary(1e-6, 1.0 - 1e-6, 0.0, 0.1, 1.0, 1.0, 1.0)
        self.assertFalse(has_b2)
        self.assertIsNone(bz2)


class TestFSC3D(unittest.TestCase):
    """3DFSC isotropic vs missing-cone anisotropy, Friedel dedup, spherical fallback & GPU==CPU."""

    @staticmethod
    def _make_synthetic_halfmaps(td: str, N: int = 64, missing_cone_deg: float = 0.0):
        rng = np.random.default_rng(2026)
        # Generate signal in Fourier space with Gaussian falloff + independent half-map noise
        kz = np.fft.fftfreq(N) * N
        ky = np.fft.fftfreq(N) * N
        kx = np.fft.rfftfreq(N) * N
        KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing="ij")
        R = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)

        # Unit-magnitude Hermitian Fourier signal so low-r shells have uniform SNR
        sig_r = rng.normal(size=(N, N, N)).astype(np.float32)
        S_raw = np.fft.rfftn(sig_r)
        S = S_raw / np.maximum(np.abs(S_raw), 1e-6)
        # Low-pass envelope: strong signal up to r ~ 0.32 * N
        env = np.exp(-0.5 * (R / (0.18 * N)) ** 2)
        if missing_cone_deg > 0.0:
            cos_c = math.cos(math.radians(missing_cone_deg))
            uz = np.abs(KZ) / np.maximum(R, 1e-6)
            in_cone = (R > 2.0) & (uz >= cos_c)
            # Attenuate signal strongly inside missing cone along Z
            env = np.where(in_cone, env * np.exp(-0.5 * (R / (0.06 * N)) ** 2), env)

        n1_raw = np.fft.rfftn(rng.normal(size=(N, N, N)).astype(np.float32))
        n2_raw = np.fft.rfftn(rng.normal(size=(N, N, N)).astype(np.float32))
        n_scale = float(np.sqrt(N ** 3))
        n1 = (n1_raw / n_scale) * 0.25
        n2 = (n2_raw / n_scale) * 0.25
        h1 = np.fft.irfftn(S * env + n1, s=(N, N, N)).astype(np.float32)
        h2 = np.fft.irfftn(S * env + n2, s=(N, N, N)).astype(np.float32)

        p1 = os.path.join(td, f"h1_{missing_cone_deg:.0f}.mrc")
        p2 = os.path.join(td, f"h2_{missing_cone_deg:.0f}.mrc")
        with mrcfile.new(p1, overwrite=True) as m:
            m.set_data(h1)
            m.voxel_size = 1.5
        with mrcfile.new(p2, overwrite=True) as m:
            m.set_data(h2)
            m.voxel_size = 1.5
        return p1, p2

    def test_isotropic_vs_anisotropic_and_gpu_cpu_parity(self):
        ctx_cpu = resolve_device("cpu")
        with tempfile.TemporaryDirectory() as td:
            p1_iso, p2_iso = self._make_synthetic_halfmaps(td, N=64, missing_cone_deg=0.0)
            p1_ani, p2_ani = self._make_synthetic_halfmaps(td, N=64, missing_cone_deg=40.0)
            mrc_out = os.path.join(td, "out_3dfsc.mrc")

            res_iso = compute_3dfsc(
                p1_iso, p2_iso, ctx_cpu, num_dirs=512, write_3dfsc_mrc=mrc_out
            )
            res_iso_fb = compute_3dfsc(
                p1_iso, p2_iso, ctx_cpu, num_dirs=512, force_spherical_fallback=True
            )
            res_ani = compute_3dfsc(p1_ani, p2_ani, ctx_cpu, num_dirs=512)

            # Isotropic map: high sphericity, high cFAR/tFAR (N=64 finite-shell min/max variance ~0.76-0.80)
            self.assertGreater(res_iso.sphericity, 0.94)
            self.assertGreater(res_iso_fb.sphericity, 0.94)
            self.assertGreater(res_iso.cfar, 0.72)
            self.assertGreater(res_iso.tfar, 0.72)

            # Anisotropic missing-cone map: sharply lower cFAR and sphericity
            self.assertLess(res_ani.cfar, 0.55)
            self.assertLess(res_ani.sphericity, res_iso.sphericity - 0.05)

            # Exact Friedel half-space deduplication check for shell 1 of N=64:
            # In Z^3, round(r)==1 includes r^2=1 (6 vecs) + r^2=2 (12 vecs, sqrt(2)=1.414<1.5)
            # = 18 full-space vectors -> exactly 9 unique Friedel pairs (double-counting kx==0 would give 13)!
            self.assertEqual(int(round(res_iso.global_counts[1])), 9)
            # Shell r=0 (DC) must be excluded from directional counts
            self.assertEqual(int(round(res_iso.global_counts[0])), 0)

            # Written 3DFSC MRC is valid
            with mrcfile.open(mrc_out, mode="r") as m:
                self.assertEqual(m.data.shape, (63, 63, 63))
                self.assertAlmostEqual(float(m.voxel_size.x), 1.5, places=4)

            # GPU == CPU parity
            ctx_auto = resolve_device("auto", gpu_id=0)
            if ctx_auto.backend == "torch-cuda":
                res_gpu = compute_3dfsc(p1_ani, p2_ani, ctx_auto, num_dirs=512)
                np.testing.assert_allclose(res_gpu.global_fsc, res_ani.global_fsc, atol=1e-5)
                self.assertAlmostEqual(res_gpu.cfar, res_ani.cfar, delta=5e-4)
                self.assertAlmostEqual(res_gpu.tfar, res_ani.tfar, delta=5e-4)
                self.assertAlmostEqual(res_gpu.sphericity, res_ani.sphericity, delta=5e-4)

    def test_spherical_surface_fallback_exact_sphere(self):
        # Constant radius R=20 sphere -> exact V = 4/3 pi R^3, A = 4 pi R^2, Psi = 1.0
        r_hemi = np.full(48 * 96, 20.0, dtype=np.float64)
        sph, vol, area = compute_sphericity_spherical_surface(r_hemi, 48, 96)
        self.assertAlmostEqual(sph, 1.0, places=4)
        self.assertAlmostEqual(vol, (4.0 / 3.0) * math.pi * (20.0 ** 3), delta=50.0)
        self.assertAlmostEqual(area, 4.0 * math.pi * (20.0 ** 2), delta=10.0)


class TestClass3DAndCTF(unittest.TestCase):
    """Sharp --skip_align ESS bounds, aligned guard, Huber 2D plane fit, and rebalancing."""

    def test_skip_align_sharp_ess_bounds_and_aligned_guard(self):
        # K=4, P_max=0.4 -> m=2, r=0.2 -> ESS_min = 1/(2*0.16 + 0.04) = 1/0.36; ESS_max = 1/(0.16 + 0.36/3) = 1/0.28
        res = compute_skip_align_ess_bounds(np.array([0.4, 0.4]), n_classes=4, do_skip_align=1)
        self.assertTrue(res["valid"])
        self.assertAlmostEqual(res["ess_min_mean"], 1.0 / 0.36, places=10)
        self.assertAlmostEqual(res["ess_max_mean"], 1.0 / 0.28, places=10)

        # K=2 -> ESS_min == ESS_max (exact equality)
        res2 = compute_skip_align_ess_bounds(np.array([0.8, 0.6]), n_classes=2, do_skip_align=1)
        self.assertTrue(res2["valid"])
        self.assertAlmostEqual(res2["ess_min_mean"], res2["ess_max_mean"], places=12)

        # Guard 1: aligned Class3D (_rlnDoSkipAlign == 0) must refuse
        res_al = compute_skip_align_ess_bounds(np.array([0.8, 0.9]), n_classes=4, do_skip_align=0)
        self.assertFalse(res_al["valid"])
        self.assertEqual(res_al["reason"], "aligned_class3d_rlnDoSkipAlign_0")

        # Guard 2: missing optimiser.star but P_max < 1/K must refuse
        res_low = compute_skip_align_ess_bounds(np.array([0.05, 0.12, 0.30]), n_classes=4, do_skip_align=None)
        self.assertFalse(res_low["valid"])
        self.assertEqual(res_low["reason"], "pmax_below_1_over_K_indicates_aligned_class3d")

    def test_huber_2d_plane_fit_recovers_tilt_with_outliers(self):
        rng = np.random.default_rng(77)
        n = 120
        x = rng.uniform(0.0, 4000.0, size=n)
        y = rng.uniform(0.0, 4000.0, size=n)
        # True 15 deg tilt along 30 deg azimuth: tan(15 deg) = 0.267949
        true_tilt = 15.0
        true_az = 30.0
        g = math.tan(math.radians(true_tilt))
        bx_true = g * math.cos(math.radians(true_az))
        by_true = g * math.sin(math.radians(true_az))
        d = 10000.0 + bx_true * (x - 2000.0) + by_true * (y - 2000.0) + rng.normal(0.0, 25.0, size=n)
        # Corrupt 15% of particles with massive 4000 A defocus outliers
        d[:18] += rng.choice([-4000.0, 4000.0], size=18)

        fit = fit_huber_plane_2d(x, y, d)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit["tilt_deg"], true_tilt, delta=0.5)
        self.assertAlmostEqual(fit["azimuth_deg"], true_az, delta=2.5)
        self.assertGreaterEqual(fit["n_outliers_3sigma"], 15)

        # Degenerate collinear coordinates -> returns None cleanly
        self.assertIsNone(fit_huber_plane_2d(x, 2.0 * x, d))

    def test_rebalance_friedel_asu_keeps_high_scale_and_raises_scf(self):
        rng = np.random.default_rng(55)
        # 80% concentrated near +Z pole, 20% uniform across sphere
        n_pole, n_uni = 4000, 1000
        v_pole = np.column_stack((0.12 * rng.normal(size=n_pole), 0.12 * rng.normal(size=n_pole), np.ones(n_pole)))
        v_pole /= np.linalg.norm(v_pole, axis=1, keepdims=True)
        v_uni = fibonacci_sphere(n_uni)
        vecs = np.vstack([v_pole, v_uni])
        # Assign higher scales to second half of pole particles
        scales = np.concatenate([rng.uniform(0.1, 0.5, 2000), rng.uniform(0.8, 1.5, 2000), rng.uniform(0.8, 1.2, n_uni)])

        keep, info = rebalance_friedel_asu(vecs, scales, symmetry="C1", n_bins=100, max_per_bin=25)
        self.assertLess(info["bin_counts_after"]["gini"], info["bin_counts_before"]["gini"])
        # High-scale pole particles preferentially retained over low-scale pole particles
        self.assertGreater(scales[keep][:500].mean(), 0.7)

        ctx_cpu = resolve_device("cpu")
        scf_before = compute_scf(vecs, ctx_cpu, scf_n=5000).scf_star
        scf_after = compute_scf(vecs[keep], ctx_cpu, scf_n=5000).scf_star
        self.assertGreater(scf_after, scf_before)


class TestCLISubcommandsEndToEnd(unittest.TestCase):
    """End-to-end CLI tests for scale, orient, class3d, ctf (JSON, plots, curation guards)."""

    def test_cli_scale_class3d_ctf_and_t40_parity(self):
        from neon_diag.__main__ import main as cli_main

        rng = np.random.default_rng(314)
        with tempfile.TemporaryDirectory() as td:
            # --- 1. Synthetic bimodal & unimodal STAR files for `scale` and `ctf` ---
            n_p = 400
            scales_bi = np.concatenate([rng.normal(0.25, 0.06, 120), rng.normal(1.05, 0.10, 280)])
            scales_uni = rng.normal(1.0, 0.12, n_p)
            mics = [f"mic_{i // 40:03d}.mrc" for i in range(n_p)]
            xs = rng.uniform(100.0, 3900.0, n_p)
            ys = rng.uniform(100.0, 3900.0, n_p)
            # 12 deg tilted ice plane per micrograph
            g = math.tan(math.radians(12.0))
            dfu = 10000.0 + g * (xs - 2000.0) + rng.normal(0.0, 20.0, n_p)
            dfv = dfu - 120.0

            def _write_star(path: str, sc: np.ndarray, cls_ids: np.ndarray, pmax: np.ndarray):
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("\n# version 50001\n\ndata_optics\n\nloop_\n")
                    fh.write("_rlnOpticsGroup #1\n_rlnImagePixelSize #2\n_rlnVoltage #3\n")
                    fh.write("1 1.0 300.0\n2 1.0 300.0\n")
                    fh.write("\n# version 50001\n\ndata_particles\n\nloop_\n")
                    fh.write(
                        "_rlnImageName #1\n_rlnMicrographName #2\n_rlnCoordinateX #3\n"
                        "_rlnCoordinateY #4\n_rlnAngleRot #5\n_rlnAngleTilt #6\n"
                        "_rlnDefocusU #7\n_rlnDefocusV #8\n_rlnDefocusAngle #9\n"
                        "_rlnOpticsGroup #10\n_rlnRandomSubset #11\n_rlnCtfScalefactor #12\n"
                        "_rlnClassNumber #13\n_rlnMaxValueProbDistribution #14\n"
                    )
                    for i in range(n_p):
                        og = 1 if i < 200 else 2
                        hs = (i % 2) + 1
                        fh.write(
                            f"{i+1:06d}@p.mrcs {mics[i]} {xs[i]:.2f} {ys[i]:.2f} "
                            f"{(i*17)%360 - 180:.2f} {(i*13)%180:.2f} "
                            f"{dfu[i]:.2f} {dfv[i]:.2f} 15.0 {og} {hs} {sc[i]:.5f} "
                            f"{int(cls_ids[i])} {pmax[i]:.5f}\n"
                        )

            c_it1 = np.array([1] * 150 + [2] * 150 + [3] * 100, dtype=np.int64)
            c_it2 = c_it1.copy()
            c_it2[:10] = 2  # 2.5% switch rate
            pmax_skip = np.full(n_p, 0.85)

            bi_star = os.path.join(td, "bi.star")
            uni_star = os.path.join(td, "uni.star")
            _write_star(bi_star, scales_bi, c_it1, pmax_skip)
            _write_star(uni_star, scales_uni, c_it2, pmax_skip)

            # `scale` bimodal: auto-filter succeeds + JSON + PNG
            sc_json = os.path.join(td, "scale.json")
            sc_png = os.path.join(td, "scale.png")
            sc_out = os.path.join(td, "bi_filt.star")
            rc = cli_main(
                ["--device", "cpu", "--json", sc_json, "scale", bi_star, "--filter-out", sc_out, "--plot", sc_png]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(sc_png))
            with open(sc_json, "r", encoding="utf-8") as fh:
                j_sc = json.load(fh)
            self.assertTrue(j_sc["gmm"]["is_bimodal"])
            self.assertGreater(j_sc["filter"]["n_kept"], 250)
            self.assertLess(j_sc["filter"]["n_kept"], 310)

            # `scale` unimodal: auto-filter MUST refuse unless --force
            with self.assertRaises(RuntimeError):
                cli_main(["--device", "cpu", "scale", uni_star, "--filter-out", os.path.join(td, "u.star")])

            # `ctf --fit-planes` recovers ~12 deg tilt + JSON + PNG
            ctf_json = os.path.join(td, "ctf.json")
            ctf_png = os.path.join(td, "ctf.png")
            rc = cli_main(
                ["--device", "cpu", "--json", ctf_json, "ctf", bi_star, "--fit-planes", "--min-particles-per-mic", "20", "--plot", ctf_png]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(ctf_png))
            with open(ctf_json, "r", encoding="utf-8") as fh:
                j_ctf = json.load(fh)
            self.assertEqual(j_ctf["plane_fits"]["n_micrographs_fitted"], 10)
            self.assertAlmostEqual(j_ctf["plane_fits"]["tilt_deg"]["median"], 12.0, delta=0.5)

            # `class3d` multi-iter trajectory + lossless --select-classes + PNG + JSON
            c3d_dir = os.path.join(td, "Class3D")
            os.makedirs(c3d_dir, exist_ok=True)
            it1 = os.path.join(c3d_dir, "run_it001_data.star")
            it2 = os.path.join(c3d_dir, "run_it002_data.star")
            opt2 = os.path.join(c3d_dir, "run_it002_optimiser.star")
            _write_star(it1, scales_bi, c_it1, pmax_skip)
            _write_star(it2, scales_bi, c_it2, pmax_skip)
            with open(opt2, "w", encoding="utf-8") as fh:
                fh.write("\n# version 50001\n\ndata_optimiser_general\n\n_rlnDoSkipAlign 1\n")

            c3d_json = os.path.join(td, "c3d.json")
            c3d_png = os.path.join(td, "c3d.png")
            c3d_sel = os.path.join(td, "sel.star")
            rc = cli_main(
                [
                    "--device", "cpu", "--json", c3d_json,
                    "class3d", "--dir", c3d_dir,
                    "--select-classes", "1", "2", "--out", c3d_sel,
                    "--plot", c3d_png,
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(c3d_png))
            with open(c3d_json, "r", encoding="utf-8") as fh:
                j_c3d = json.load(fh)
            self.assertAlmostEqual(j_c3d["trajectory"]["final_switch_rate"], 10.0 / n_p, places=6)
            self.assertTrue(j_c3d["single_iter_skip_align_ess"]["valid"])
            self.assertEqual(j_c3d["selection"]["n_kept"], 300)

            # --- 2. Gate 2 regression: OOM string detection & Class3D it000 auto-discovery filter ---
            from neon_diag._device import is_cuda_oom
            from neon_diag.cmd_class3d import discover_class3d_files

            self.assertTrue(is_cuda_oom(RuntimeError("cuFFT error: CUFFT_ALLOC_FAILED")))
            self.assertTrue(is_cuda_oom(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")))
            self.assertFalse(is_cuda_oom(RuntimeError("unrelated runtime error")))
            it0_path = os.path.join(c3d_dir, "run_it000_data.star")
            with open(it0_path, "w", encoding="utf-8") as fh:
                fh.write("data_particles\nloop_\n_rlnImageName #1\n1@a.mrcs\n")
            disc = discover_class3d_files(c3d_dir, None)
            self.assertEqual([it for it, _ in disc], [1, 2], f"it000 was not filtered: {disc}")

            # --- 3. T40 3DFSC Parity Test (if NEON_TEST_T40_DIR is provided) ---
            t40_dir = os.environ.get("NEON_TEST_T40_DIR", "")
            h1 = os.path.join(t40_dir, "T40_map1_Masked_144.mrc") if t40_dir else ""
            h2 = os.path.join(t40_dir, "T40_map2_Masked_144.mrc") if t40_dir else ""
            if h1 and os.path.isfile(h1) and os.path.isfile(h2):
                o_json = os.path.join(td, "t40.json")
                o_png = os.path.join(td, "t40.png")
                rc = cli_main(
                    [
                        "--device", "auto", "--gpu-id", "0", "--json", o_json,
                        "orient", "--half1", h1, "--half2", h2, "--apix", "1.31", "--plot", o_png,
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(os.path.isfile(o_png))
                with open(o_json, "r", encoding="utf-8") as fh:
                    j_t40 = json.load(fh)
                # Upstream T40 3DFSC reference sphericity = 0.883323; parity target <= 0.005
                self.assertAlmostEqual(j_t40["fsc3d"]["sphericity"], 0.883323, delta=0.005)


class TestCLIAliases(unittest.TestCase):
    """Verify -o / --out aliases work across all filtering/export subcommands."""

    def test_short_o_alias_all_subcommands(self):
        from neon_diag.__main__ import build_parser

        parser = build_parser()
        a_scale = parser.parse_args(["scale", "in.star", "-o", "out_scale.star"])
        self.assertEqual(a_scale.filter_out, "out_scale.star")
        a_scale2 = parser.parse_args(["scale", "in.star", "--out", "out_scale2.star"])
        self.assertEqual(a_scale2.filter_out, "out_scale2.star")

        a_orient = parser.parse_args(["orient", "-i", "in.star", "--rebalance", "-o", "out_orient.star"])
        self.assertEqual(a_orient.out, "out_orient.star")

        a_c3d = parser.parse_args(["class3d", "in.star", "--select-classes", "1", "-o", "out_c3d.star"])
        self.assertEqual(a_c3d.out, "out_c3d.star")

        a_ctf = parser.parse_args(["ctf", "in.star", "-o", "out_ctf.star"])
        self.assertEqual(a_ctf.filter_out, "out_ctf.star")
        a_ctf2 = parser.parse_args(["ctf", "in.star", "--out", "out_ctf2.star"])
        self.assertEqual(a_ctf2.filter_out, "out_ctf2.star")


if __name__ == "__main__":
    unittest.main()
