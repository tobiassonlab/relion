from pathlib import Path
from typing import Optional, List
from rich.console import Console

import starfile
import typer
import subprocess
import os
import shutil
import tempfile

from ._utils import (
    create_denoising_directory_structure,
    parse_training_tomograms,
    generate_training_tomograms_star,
    find_tomogram_halves,
    generate_train_config_json,
    generate_train_data_config_json,
    save_json,
    save_tilt_series_stars,
    save_global_star,
)
from .constants import TRAIN_CONFIG_PREFIX, TRAIN_DATA_CONFIG_PREFIX, MODEL_NAME
from .._cli import cli
from ..._utils.relion import relion_pipeline_job

console = Console(record=True)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  

_MIN_LOCAL_STAGE_FREE_BYTES = 20 * 1024 * 1024 * 1024


def _resolve_local_stage_base(output_directory: Path) -> Optional[Path]:
    """Return a local staging directory if enabled, on a different filesystem, and >= 20 GiB free."""
    if os.environ.get("RELION_LOCAL_STAGE_OUT", "1") == "0":
        return None
    stage_base_str = os.environ.get("RELION_LOCAL_CACHE_DIR") or os.environ.get("TMPDIR")
    if not stage_base_str:
        return None
    stage_base = Path(stage_base_str)
    try:
        if not stage_base.is_dir():
            return None
        if os.stat(output_directory).st_dev == os.stat(stage_base).st_dev:
            return None
        if shutil.disk_usage(stage_base).free < _MIN_LOCAL_STAGE_FREE_BYTES:
            return None
    except OSError:
        return None
    return stage_base


@cli.command(name='cryoCARE:train')
@relion_pipeline_job
def cryoCARE_train(
        tomogram_star_file: Path = typer.Option(...),
        output_directory: Path = typer.Option(...),
        training_tomograms: Optional[str] = typer.Option(None),
        cryocare_path: Optional[Path] = typer.Option(""),
        number_training_subvolumes: int = typer.Option(1200),
        subvolume_sidelength: int = typer.Option(72),
        gpu: Optional[List[int]] = typer.Option(None)
):
    """Train a denoising model using cryoCARE (>=v0.2.1)
    
    Requires that two tomograms have been generated using the same sample.
    These can be generated via taking odd/even frames during motion correction
    (optimal) or by taking odd/even tilts during tomogram reconstruction.

    The location of tomograms should be specified in the tomogram star file for all tilt series with the headers:
    `rlnTomoReconstructedTomogramHalf1` and `rlnTomoReconstructedTomogramHalf2`.


    Parameters
    ----------
    tomogram_star_file: Path
        RELION global tomogram STAR file from a RELION Reconstruct Tomogram job.
    output_directory: Path
        directory in which results will be stored.
    training_tomograms: Optional[str]
        tomograms which are to be used for denoise neural network training.
        User should enter tomogram names as rlnTomoName, separated by colons, e.g. TS_1:TS_2
    cryocare_path: Optional[Path]
        directory where the cryoCARE executables can be found. This can be
        left empty if the cryoCARE executables are already in the PATH
    number_training_subvolumes: int
        Number of sub-volumes to be extracted per training tomogram
        Corresponds to num_slices in cryoCARE_extract_train_data.py.
        Default is 1200.
        Number of normalisation samples will be 10% of this value.
    subvolume_sidelength: int
        Dimensions (for XYZ, in pixels) of the subvolumes extracted for training
        Default is 72. This number should not be lower than 64.
        Corresponds to patch_shape in cryoCARE_extract_train_data.py
    gpu: Optional[List[int]]
        Specify which GPU to use.
    """
    if not tomogram_star_file.exists():
        e = 'Could not find tomogram star file'
        console.log(f'ERROR: {e}')
        raise RuntimeError(e)

    cryocare_path_str = "" if cryocare_path is None else str(cryocare_path)
    if cryocare_path_str == "." and not os.path.isfile(str(Path(cryocare_path_str) / "cryoCARE_train.py")):
        cryocare_path_str = ""
    if cryocare_path_str != "":
        train_executable = str(Path(cryocare_path_str) / "cryoCARE_train.py")
        if not os.path.isfile(train_executable):
            e = 'Could not find cryoCARE_train.py executable in the input path: ' + cryocare_path_str
            console.log(f'ERROR: {e}')
            raise RuntimeError(e)
        extract_train_data_executable = str(Path(cryocare_path_str) / "cryoCARE_extract_train_data.py")
        if not os.path.isfile(extract_train_data_executable):
            e = 'Could not find cryoCARE_extract_train_data.py executable in the input path: ' + cryocare_path_str
            console.log(f'ERROR: {e}')
            raise RuntimeError(e)
    else:
        train_executable = "cryoCARE_train.py"
        extract_train_data_executable = "cryoCARE_extract_train_data.py"


    global_star = starfile.read(tomogram_star_file, always_dict=True, parse_as_string=['rlnTomoName'])['global']

    if not 'rlnTomoReconstructedTomogramHalf1' in global_star.columns:
        e = 'Could not find rlnTomoReconstructedTomogramHalf1 in tomogram star file.'
        console.log(f'ERROR: {e}')
        raise RuntimeError(e)

    training_dir, tomogram_dir, tilt_series_dir = \
        create_denoising_directory_structure(
            output_directory=output_directory,
            training_job=True,
        )

    training_tomograms = parse_training_tomograms(training_tomograms)

    training_tomograms_star = generate_training_tomograms_star(
        global_star=global_star,
        training_tomograms=training_tomograms,
    )

    even_tomos, odd_tomos = find_tomogram_halves(training_tomograms_star)

    console.log('Beginning to train denoise model.')

    stage_base = _resolve_local_stage_base(output_directory)
    local_stage_dir: Optional[Path] = None
    if stage_base is not None:
        local_stage_dir = Path(tempfile.mkdtemp(prefix="cryocare_train_", dir=str(stage_base)))
        patch_dir = local_stage_dir / "training"
        model_out_dir = local_stage_dir / "model_out"
        patch_dir.mkdir(parents=True, exist_ok=True)
        model_out_dir.mkdir(parents=True, exist_ok=True)
        console.log(f'Staging cryoCARE training patches locally in {local_stage_dir}')
    else:
        patch_dir = training_dir
        model_out_dir = output_directory

    try:
        train_data_config_json = generate_train_data_config_json(
            even_tomos=even_tomos,
            odd_tomos=odd_tomos,
            training_dir=patch_dir,
            number_training_subvolumes=number_training_subvolumes,
            subvolume_dimensions=subvolume_sidelength,
        )

        save_json(
            training_dir=training_dir,
            output_json=train_data_config_json,
            json_prefix=TRAIN_DATA_CONFIG_PREFIX,
        )

        extract_conf = training_dir / f"{TRAIN_DATA_CONFIG_PREFIX}.json"
        subprocess.run(
            [extract_train_data_executable, "--conf", str(extract_conf)],
            check=True,
            stderr=subprocess.STDOUT,
        )

        train_config_json = generate_train_config_json(
            training_dir=patch_dir,
            output_directory=model_out_dir,
            model_name=MODEL_NAME,
            gpu=gpu,
        )

        save_json(
            training_dir=training_dir,
            output_json=train_config_json,
            json_prefix=TRAIN_CONFIG_PREFIX,
        )

        train_conf = training_dir / f"{TRAIN_CONFIG_PREFIX}.json"
        subprocess.run(
            [train_executable, "--conf", str(train_conf)],
            check=True,
        )

        if local_stage_dir is not None:
            staged_model = model_out_dir / f"{MODEL_NAME}.tar.gz"
            if not staged_model.exists():
                raise RuntimeError(
                    f"cryoCARE training completed without creating expected model archive: {staged_model}"
                )
            dest_model = output_directory / f"{MODEL_NAME}.tar.gz"
            tmp_model = output_directory / f".{MODEL_NAME}.tar.gz.tmp.{os.getpid()}"
            try:
                shutil.copy2(staged_model, tmp_model)
                os.replace(tmp_model, dest_model)
            except Exception:
                if tmp_model.exists():
                    tmp_model.unlink()
                raise
    finally:
        if local_stage_dir is not None:
            shutil.rmtree(local_stage_dir, ignore_errors=True)

    save_tilt_series_stars(
        global_star=global_star,
        tilt_series_dir=tilt_series_dir,
    )

    save_global_star(
        global_star=global_star,
        output_directory=output_directory,
    )

    if Path(f'{output_directory}/{MODEL_NAME}.tar.gz').exists():
        console.log(f'Finished training denoise model.')
        console.log(f'Denoising model can be found in {output_directory}/{MODEL_NAME}.tar.gz')
    else:
        e = f'Could not find denoise model ({MODEL_NAME}.tar.gz) in {output_directory}. Training has likely failed.'
        raise RuntimeError(e)

    console.save_html(str(output_directory / 'log.html'), clear=False)
    console.save_text(str(output_directory / 'log.txt'), clear=False)
