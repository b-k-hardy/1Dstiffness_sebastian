"""Script to generate images using `cheart-image.out`

I've also included some helper scripts that I'm running to make sure that my P files parameters are correct!"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import tqdm


def _load_dfile(f: str | Path) -> np.ndarray:
    """Load a D file and return the data as a numpy array"""

    f = Path(f)
    data = np.loadtxt(f, skiprows=1)

    return data


def generate_displacement_file(f: str | Path, x0: np.ndarray) -> None:
    f = Path(f)
    with Path.open(f) as fh:
        header = fh.readline().strip()  # e.g. "5234 3"
    current_position = np.loadtxt(f, skiprows=1)

    if current_position.shape != x0.shape:
        raise ValueError(f"{f.name}: shape {current_position.shape} != reference {x0.shape}")

    displacement = current_position - x0
    out = f.with_name(re.sub(r"^X-", "U-", f.name))  # X-12.D -> U-12.D, same folder
    np.savetxt(out, displacement, header=header, comments="", fmt="%.16e")
    return out


def grid_from_mesh_series(
    files: Iterable[str | Path],
    spacing: float = 1.0,
    pad_vox: int = 3,
    snap: bool = True,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bounding box over all timesteps -> (origin, dims) for voxelization.

    origin : (3,) position of the FIRST VOXEL CENTER (ITK/SimpleITK/VTK convention)
    dims   : (3,) number of voxels per axis
    Mesh units == image units (mm here).
    """
    files = sorted(files)
    spacing = np.broadcast_to(np.asarray(spacing, float), (3,))

    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for f in files:
        X = _load_dfile(f)
        fmin, fmax = X.min(0), X.max(0)
        lo, hi = np.minimum(lo, fmin), np.maximum(hi, fmax)
        if verbose:
            print(f"{Path(f).name:>30s}  min {np.round(fmin, 2)}  max {np.round(fmax, 2)}")

    lo_pad = lo - pad_vox * spacing
    hi_pad = hi + pad_vox * spacing

    origin = np.floor(lo_pad / spacing) * spacing if snap else lo_pad
    dims = (
        np.ceil((hi_pad - origin) / spacing).astype(int) + 1
    )  # +1: last voxel center reaches hi_pad

    if verbose:
        print(
            f"\nMesh bbox (all t): {np.round(lo, 2)} -> {np.round(hi, 2)}  "
            f"(extent {np.round(hi - lo, 2)} mm)"
        )
        print(
            f"Origin: {origin}   Dims: {dims}   "
            f"Image extent: {origin} -> {origin + (dims - 1) * spacing}"
        )

    return origin, dims


def main() -> None:
    # NEED TO MAKE SURE FILES GO INTO CORRECT DIRECTORY AND THEN I'M GOOD!

    stiffness_multipliers = [0.5, 0.75, 1.0, 1.25, 1.5]
    dt = 20  # in milliseconds

    for multiplier in stiffness_multipliers:
        print(f"Generating images for stiffness multiplier {multiplier}...")
        directory = Path(__file__).parent / f"high_fluid/coarse_mesh/results5_{multiplier}"

        outdir = Path(__file__).parent / f"high_fluid/coarse_images/results5_{multiplier}"
        outdir.mkdir(parents=True, exist_ok=True)

        file_list = sorted(directory.glob("X-*.D"))

        reference_position = _load_dfile(directory / "X-0.D")

        for f in tqdm.tqdm(file_list, desc="Generating displacement files"):
            generate_displacement_file(f, reference_position)

        for nt in tqdm.tqdm(range(0, 1000, dt), desc="Generating images"):
            cmd = [
                "cheart-image.out",
                "../../generate_image.P",
                f"-#TIMESTEP={nt}",
                f"-#K={multiplier}",
            ]

            results = subprocess.run(cmd, cwd=outdir, check=True, capture_output=True, text=True)  # noqa: S603  (args built from local files, no shell)
            # print(results.stdout)
        print(f"Finished generating images for stiffness multiplier {multiplier}.\n")


if __name__ == "__main__":
    main()
