# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Wave 2 unit tests: BoxNet2 multi-setting sweep, universal mask-filter, masked CTF, import-polish, PDF reports."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from warp.boxnet2_runner import (
    PickPreset,
    extract_boxnet2_tiles,
    infer_micrograph_boxnet2,
    preprocess_boxnet2_image,
    resample_to_8_angpix,
    stitch_boxnet2_tiles,
)
from warp.boxnet_mask import (
    apply_soft_contaminant_mask,
    combine_masks,
    compute_consensus_picks,
    filter_coords_against_mask,
    parse_pick_presets,
    run_ctf_restore,
    run_mask_filter,
    run_mask_micrographs,
)
from warp.import_polish import run_import_polish
from warp.reporting import write_motion_ctf_pdf, write_picking_sweep_pdf
from warp.star_io import (
    StarBlock,
    make_default_optics_block,
    read_star_blocks,
    write_star_blocks,
)
from warp.xml_bridge import write_minimal_warp_movie_xml


class TestWarpPipelines(unittest.TestCase):
    def test_boxnet2_tile_stitch_roundtrip_and_single_pass_sweep(self) -> None:
        # Synthetic 1024x1024 micrograph at 2.0 A/px -> 256x256 at 8.0 A/px
        rng = np.random.default_rng(42)
        mic = rng.normal(10.0, 2.0, size=(1024, 1024)).astype(np.float32)
        img8, sx, sy = resample_to_8_angpix(mic, src_angpix=2.0, target_angpix=8.0)
        self.assertEqual(img8.shape, (256, 256))
        self.assertAlmostEqual(sx, 0.25)
        self.assertAlmostEqual(sy, 0.25)

        norm8 = preprocess_boxnet2_image(img8)
        self.assertEqual(norm8.shape, (256, 256))
        tiles, meta = extract_boxnet2_tiles(norm8)
        stitched = stitch_boxnet2_tiles(tiles, meta)
        self.assertEqual(stitched.shape, (1, 256, 256))
        np.testing.assert_allclose(stitched[0], norm8, atol=1e-5)

        # Synthetic 3-class BoxNet2 mock network with 2 particles (one near contaminant, one in clean ice)
        def mock_net(tiles_in: np.ndarray) -> np.ndarray:
            n, th, tw = tiles_in.shape
            out = np.zeros((n, 3, th, tw), dtype=np.float32)
            out[:, 0, :, :] = 1.0  # background (sums to 1.0)
            # Place contaminant blob (class 2) in top-left corner of valid interior (64+10..64+70)
            out[:, 2, 74:134, 74:134] = 0.98
            out[:, 0, 74:134, 74:134] = 0.02
            # Particle A: high score (0.95) in clean ice at (y=200, x=200) -> tile coord (264, 264)
            out[:, 1, 260:268, 260:268] = 0.95
            out[:, 0, 260:268, 260:268] = 0.05
            # Particle B: medium score (0.65) in clean ice at (y=180, x=150) -> tile coord (244, 214)
            out[:, 1, 240:248, 210:218] = 0.65
            out[:, 0, 240:248, 210:218] = 0.35
            # Particle C: high score (0.92) right next to contaminant edge (70, 70) -> (72, 72) dist=22.6 A < 40 A radius
            out[:, 1, 134:138, 134:138] = 0.92
            out[:, 0, 134:138, 134:138] = 0.08
            return out

        presets = [
            PickPreset("bn2_t0.5_d80_m0", "boxnet2", 0.5, 80.0, 0.0),
            PickPreset("bn2_t0.8_d80_m0", "boxnet2", 0.8, 80.0, 0.0),
            PickPreset("bn2_t0.5_d80_m200", "boxnet2", 0.5, 80.0, 200.0),
        ]
        with tempfile.TemporaryDirectory() as td:
            mtif = Path(td) / "mic01.tif"
            picks_map, mask8, mpct = infer_micrograph_boxnet2(
                mic, src_angpix=2.0, session_or_fn=mock_net, presets=presets, mask_out_tif=mtif
            )
            self.assertTrue(mtif.is_file())
            self.assertGreater(mpct, 3.0)
            # At t=0.5, m=0: Particle A and B survive; Particle C is culled by contaminant radius
            self.assertEqual(len(picks_map["bn2_t0.5_d80_m0"]), 2)
            # At t=0.8, m=0: only Particle A (0.95) survives
            self.assertEqual(len(picks_map["bn2_t0.8_d80_m0"]), 1)
            # At t=0.5, m=200 A: stricter distance keeps only Particle A far from contaminant
            self.assertGreaterEqual(len(picks_map["bn2_t0.5_d80_m0"]), len(picks_map["bn2_t0.5_d80_m200"]))

    def test_parse_presets_and_consensus_picks(self) -> None:
        presets = parse_pick_presets(
            engine="both", threshold=0.5, diameter=150.0, mask_distance=20.0, presets_spec="t=0.3,0.7;d=150;m=0,20"
        )
        # 2 engines x 5 unique tuples (primary + 4 Cartesian)
        self.assertEqual(len(presets), 10)
        self.assertEqual(presets[0].engine, "boxnet3")

        c3 = {"mic01": [(100.0, 100.0, 0.9), (300.0, 300.0, 0.8)]}
        c2 = {"mic01": [(102.0, 99.0, 0.85), (500.0, 500.0, 0.7)]}
        cons, jaccard = compute_consensus_picks(c3, c2, match_radius_px=10.0)
        self.assertEqual(len(cons["mic01"]), 1)
        self.assertAlmostEqual(jaccard, 1.0 / 3.0, places=4)

    def test_universal_mask_filter_coords_and_particles_and_union(self) -> None:
        mask_a = np.zeros((100, 100), dtype=np.float32)
        mask_a[0:30, 0:30] = 1.0
        mask_b = np.zeros((100, 100), dtype=np.float32)
        mask_b[70:100, 70:100] = 1.0
        comb = combine_masks(mask_a, mask_b, mode="union")
        assert comb is not None
        self.assertAlmostEqual(float(comb.mean()), 0.18, places=3)

        keep = filter_coords_against_mask(
            [(100.0, 100.0), (400.0, 400.0), (750.0, 750.0)],
            comb,
            mic_width=800,
            mic_height=800,
            mic_angpix=1.0,
            diameter_angst=100.0,
            min_mask_distance_angst=20.0,
        )
        self.assertEqual(keep, [False, True, False])

        # Test end-to-end run_mask_filter on autopick.star and particles.star
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            import tifffile  # type: ignore

            mdir = root / "masks"
            mdir.mkdir()
            tifffile.imwrite(str(mdir / "mic01.tif"), mask_a)

            # Autopick STAR
            cfile = root / "mic01_topaz.star"
            write_star_blocks(
                cfile,
                [
                    StarBlock(
                        name="coordinates",
                        columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                        rows=[
                            {"_rlnCoordinateX": "50.0", "_rlnCoordinateY": "50.0", "_rlnAutopickFigureOfMerit": "2.0"},
                            {"_rlnCoordinateX": "500.0", "_rlnCoordinateY": "500.0", "_rlnAutopickFigureOfMerit": "3.0"},
                        ],
                    )
                ],
            )
            ap_in = root / "autopick.star"
            write_star_blocks(
                ap_in,
                [
                    StarBlock(
                        name="coordinate_files",
                        columns=["_rlnMicrographName", "_rlnMicrographCoordinates"],
                        rows=[{"_rlnMicrographName": "Movies/mic01.mrc", "_rlnMicrographCoordinates": str(cfile)}],
                    )
                ],
            )
            out_ap_dir = root / "out_ap"
            rc = run_mask_filter(
                argparse.Namespace(
                    in_star=str(ap_in),
                    out_dir=str(out_ap_dir),
                    masks_star=None,
                    mask_dir=str(mdir),
                    mask_dir_secondary=None,
                    combine="union",
                    in_mics=None,
                    generate_if_missing=False,
                    boxnet3_model=None,
                    boxnet2_model=None,
                    diameter=100.0,
                    mask_distance=20.0,
                    max_mask_pct=100.0,
                    max_ctf_res=999.0,
                    in_place=False,
                    workers=2,
                    warp_bin=None,
                    gpu="",
                    perdevice=None,
                    scratch_dir=None,
                    pipeline_control=None,
                    neon_dry_run=False,
                    telemetry_json=None,
                )
            )
            self.assertEqual(rc, 0)
            out_cf = read_star_blocks(out_ap_dir / "autopick.star")["coordinate_files"].rows[0]
            kept_c = read_star_blocks(out_cf["_rlnMicrographCoordinates"])["coordinates"].rows
            self.assertEqual(len(kept_c), 1)
            self.assertAlmostEqual(float(kept_c[0]["_rlnCoordinateX"]), 500.0)

            # Particles STAR preserving _rlnRandomSubset and data_optics
            p_in = root / "particles.star"
            write_star_blocks(
                p_in,
                [
                    make_default_optics_block(pixel_size=1.0, original_pixel_size=1.0, image_size=128, is_particles=True),
                    StarBlock(
                        name="particles",
                        columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnMicrographName", "_rlnOpticsGroup", "_rlnRandomSubset"],
                        rows=[
                            {"_rlnCoordinateX": "50.0", "_rlnCoordinateY": "50.0", "_rlnMicrographName": "Movies/mic01.mrc", "_rlnOpticsGroup": "1", "_rlnRandomSubset": "1"},
                            {"_rlnCoordinateX": "550.0", "_rlnCoordinateY": "550.0", "_rlnMicrographName": "Movies/mic01.mrc", "_rlnOpticsGroup": "1", "_rlnRandomSubset": "2"},
                        ],
                    ),
                ],
            )
            out_p_dir = root / "out_parts"
            rc2 = run_mask_filter(
                argparse.Namespace(
                    in_star=str(p_in),
                    out_dir=str(out_p_dir),
                    masks_star=None,
                    mask_dir=str(mdir),
                    mask_dir_secondary=None,
                    combine="union",
                    in_mics=None,
                    generate_if_missing=False,
                    boxnet3_model=None,
                    boxnet2_model=None,
                    diameter=100.0,
                    mask_distance=20.0,
                    max_mask_pct=100.0,
                    max_ctf_res=999.0,
                    in_place=False,
                    workers=2,
                    warp_bin=None,
                    gpu="",
                    perdevice=None,
                    scratch_dir=None,
                    pipeline_control=None,
                    neon_dry_run=False,
                    telemetry_json=None,
                )
            )
            self.assertEqual(rc2, 0)
            p_out_blks = read_star_blocks(out_p_dir / "particles.star")
            self.assertIn("optics", p_out_blks)
            self.assertEqual(len(p_out_blks["particles"].rows), 1)
            self.assertEqual(p_out_blks["particles"].rows[0]["_rlnRandomSubset"], "2")

    def test_soft_contaminant_masking_and_ctf_restore(self) -> None:
        # Inject bright gold-like contaminant patch into left quarter of synthetic micrograph
        rng = np.random.default_rng(7)
        clean = rng.normal(100.0, 5.0, size=(512, 512)).astype(np.float32)
        contaminated = clean.copy()
        contaminated[:, :128] += 500.0  # massive gold foil contrast

        mask_8a = np.zeros((64, 64), dtype=np.float32)
        mask_8a[:, :16] = 1.0

        masked, mpct, applied = apply_soft_contaminant_mask(
            contaminated, mask_8a, mic_angpix=1.0, feather_angst=32.0, fill_mode="mean"
        )
        self.assertTrue(applied)
        self.assertAlmostEqual(mpct, 25.0, places=1)
        # Gold spike is gone (replaced with clean-ice median ~100)
        self.assertLess(abs(float(masked[:, :100].mean()) - 100.0), 2.0)
        # Clean ice far from mask is untouched!
        np.testing.assert_allclose(masked[:, 256:], clean[:, 256:], atol=1e-4)

        # End-to-end mask-micrographs + ctf-restore preserves untouched original path!
        with tempfile.TemporaryDirectory() as td:
            import mrcfile  # type: ignore
            import tifffile  # type: ignore

            root = Path(td)
            mic_p = root / "Movies" / "mic01.mrc"
            mic_p.parent.mkdir()
            with mrcfile.new(str(mic_p), overwrite=True) as fh:
                fh.set_data(contaminated)
                fh.voxel_size = (1.0, 1.0, 1.0)
            mdir = root / "masks"
            mdir.mkdir()
            tifffile.imwrite(str(mdir / "mic01.tif"), mask_8a)

            in_mics = root / "corrected_micrographs.star"
            write_star_blocks(
                in_mics,
                [
                    make_default_optics_block(pixel_size=1.0, original_pixel_size=1.0),
                    StarBlock(
                        name="micrographs",
                        columns=["_rlnMicrographName", "_rlnOpticsGroup"],
                        rows=[{"_rlnMicrographName": str(mic_p), "_rlnOpticsGroup": "1"}],
                    ),
                ],
            )
            mm_out = root / "masked_job"
            rc = run_mask_micrographs(
                argparse.Namespace(
                    in_mics=str(in_mics),
                    out_dir=str(mm_out),
                    masks_star=None,
                    mask_dir=str(mdir),
                    generate_if_missing=False,
                    mask_engine="boxnet3",
                    boxnet3_model=None,
                    boxnet2_model=None,
                    feather_angst=32.0,
                    fill_mode="mean",
                    max_mask_pct=95.0,
                    workers=2,
                    warp_bin=None,
                    gpu="",
                    perdevice=None,
                    scratch_dir=None,
                    pipeline_control=None,
                    neon_dry_run=False,
                    telemetry_json=None,
                )
            )
            self.assertEqual(rc, 0)
            masked_star = mm_out / "masked_micrographs.star"
            self.assertTrue(masked_star.is_file())

            # Simulate CTFFIND writing .ctf + _ctffind4.log into masked_mics/ and micrographs_ctf.star
            fake_ctf = root / "micrographs_ctf.star"
            m_blks = read_star_blocks(masked_star)
            m_blks["micrographs"].ensure_column("_rlnDefocusU", "15000.0")
            write_star_blocks(fake_ctf, [m_blks["optics"], m_blks["micrographs"]])
            fake_ps = mm_out / "masked_mics" / "mic01.ctf"
            fake_log = mm_out / "masked_mics" / "mic01_ctffind4.log"
            fake_ps.write_bytes(b"CTF")
            fake_log.write_text("LOG\n", encoding="utf-8")

            rc_r = run_ctf_restore(
                argparse.Namespace(
                    ctf_star=str(fake_ctf),
                    mask_map=str(mm_out / "mask_map.json"),
                    out_star=None,
                    cleanup_masked=True,
                    pipeline_control=None,
                )
            )
            self.assertEqual(rc_r, 0)
            restored = read_star_blocks(fake_ctf)["micrographs"].rows[0]
            self.assertEqual(restored["_rlnMicrographName"], str(mic_p))
            # Temporary masked .mrc removed while CTFFIND .ctf & .log outputs survive intact!
            self.assertFalse((mm_out / "masked_mics" / "mic01.mrc").exists())
            self.assertTrue(fake_ps.is_file())
            self.assertTrue(fake_log.is_file())

    def test_import_polish_upgrades_legacy_warp_particles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            import mrcfile  # type: ignore

            root = Path(td)
            warp_dir = root / "ext_warp"
            (warp_dir / "average").mkdir(parents=True)
            movies_dir = root / "raw_movies"
            movies_dir.mkdir()

            # Synthetic 4-frame movie + aligned average + Warp XML
            with mrcfile.new(str(movies_dir / "mic01.mrc"), overwrite=True) as fh:
                fh.set_data(np.zeros((4, 64, 64), dtype=np.float32))
            with mrcfile.new(str(warp_dir / "average" / "mic01.mrc"), overwrite=True) as fh:
                fh.set_data(np.zeros((64, 64), dtype=np.float32))
            write_minimal_warp_movie_xml(warp_dir / "mic01.xml", pixel_size=0.885, voltage_kv=200.0, cs_mm=1.4, defocus_um=1.5)

            # Legacy Windows Warp 1.0.9 particles.star (no data_optics, rlnOriginX/Y in px)
            legacy_p = warp_dir / "particles.star"
            write_star_blocks(
                legacy_p,
                [
                    StarBlock(
                        name="",
                        columns=[
                            "_rlnCoordinateX",
                            "_rlnCoordinateY",
                            "_rlnMicrographName",
                            "_rlnImageName",
                            "_rlnOriginX",
                            "_rlnOriginY",
                            "_rlnDetectorPixelSize",
                            "_rlnMagnification",
                            "_rlnVoltage",
                            "_rlnSphericalAberration",
                            "_rlnAmplitudeContrast",
                        ],
                        rows=[
                            {
                                "_rlnCoordinateX": "32.0",
                                "_rlnCoordinateY": "32.0",
                                "_rlnMicrographName": "mic01.mrc",
                                "_rlnImageName": "000001@particles/mic01.mrcs",
                                "_rlnOriginX": "2.0",
                                "_rlnOriginY": "-1.0",
                                "_rlnDetectorPixelSize": "5.0",
                                "_rlnMagnification": "56497.175",
                                "_rlnVoltage": "200.0",
                                "_rlnSphericalAberration": "1.4",
                                "_rlnAmplitudeContrast": "0.1",
                            }
                        ],
                    )
                ],
            )

            out_dir = root / "PolishImport"
            rc = run_import_polish(
                argparse.Namespace(
                    warp_dir=str(warp_dir),
                    movies_dir=str(movies_dir),
                    out_dir=str(out_dir),
                    in_particles=str(legacy_p),
                    gainref="",
                    defect_file="",
                    angpix=0.885,
                    bin_factor=1.0,
                    dose_per_frame=1.277,
                    pre_exposure=0.0,
                    voltage=200.0,
                    cs=1.4,
                    amplitude_contrast=0.1,
                    n_frames=4,
                    pipeline_control=None,
                    neon_dry_run=False,
                )
            )
            self.assertEqual(rc, 0)
            corr_blks = read_star_blocks(out_dir / "corrected_micrographs.star")
            p_blks = read_star_blocks(out_dir / "particles.star")
            self.assertIn("optics", p_blks)
            self.assertEqual(p_blks["optics"].rows[0]["_rlnCtfDataAreCtfPremultiplied"], "0")
            p0 = p_blks["particles"].rows[0]
            self.assertEqual(p0["_rlnMicrographName"], corr_blks["micrographs"].rows[0]["_rlnMicrographName"])
            self.assertIn("_rlnOriginXAngst", p0)
            self.assertNotIn("_rlnDetectorPixelSize", p0)
            self.assertAlmostEqual(float(p0["_rlnOriginXAngst"]), 2.0 * 0.885, places=2)

    def test_headless_okabe_ito_pdfs_and_cli_dry_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = write_motion_ctf_pdf(
                Path(td) / "mc.pdf",
                title="Test Motion CTF",
                total_motion=[10.0, 12.5, 9.8],
                early_motion=[3.1, 4.0, 2.9],
                defocus_um=[1.2, 1.5, 1.8],
                astig_angst=[120.0, 250.0, 180.0],
                ctf_res_angst=[3.4, 3.8, 4.1],
                mask_pct=[5.0, 12.0, 8.5],
            )
            self.assertGreater(p1.stat().st_size, 1000)

            p2 = write_picking_sweep_pdf(
                Path(td) / "pick.pdf",
                title="Test Pick Sweep",
                primary_counts=[120, 150, 95],
                mask_pcts=[5.0, 12.0, 8.5],
                preset_summary=[
                    {"preset_id": "boxnet3_t0.50_d150_m20", "total_picks": 365},
                    {"preset_id": "boxnet2_t0.50_d150_m20", "total_picks": 410},
                ],
            )
            self.assertGreater(p2.stat().st_size, 1000)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        for sub_argv in (
            ["probe", "--json", "--allow-missing"],
            ["preprocess", "--i", "a.star", "--o", "/tmp/x", "--neon-dry-run"],
            ["motion-ctf", "--i", "a.star", "--o", "/tmp/x", "--neon-dry-run"],
            ["ctf", "--i", "a.star", "--o", "/tmp/x", "--reuse-from-warp", "--neon-dry-run"],
            ["boxnet", "--i", "a.star", "--o", "/tmp/x", "--engine", "both", "--presets", "t=0.5,0.7;d=150;m=20", "--neon-dry-run"],
            ["mask-filter", "--i", "a.star", "--o", "/tmp/x", "--neon-dry-run"],
            ["mask-micrographs", "--i", "a.star", "--o", "/tmp/x", "--neon-dry-run"],
            ["extract", "--i", "a.star", "--coords", "b.star", "--o", "/tmp/x", "--box-size", "256", "--source", "movie", "--neon-dry-run"],
            ["import-polish", "--warp-dir", "/tmp/w", "--movies-dir", "/tmp/m", "--o", "/tmp/x", "--angpix", "0.885", "--dose-per-frame", "1.2", "--neon-dry-run"],
        ):
            proc = subprocess.run([sys.executable, "-m", "warp", *sub_argv], capture_output=True, text=True, env=env, check=False)
            self.assertEqual(proc.returncode, 0, f"Failed {sub_argv}: {proc.stderr}")
            parsed = json.loads(proc.stdout)
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
