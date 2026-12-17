"""
Plane-averaged pressure drop (dP) between two fixed cut planes, headless.

Replaces the ParaView pipeline:
    Slice -> Connectivity -> Threshold(RegionId) -> IntegrateVariables -> p/A

Instead of thresholding on a RegionId (whose numbering is not stable between
ParaView and PyVista), each slice keeps the connected region closest to the
plane origin. Put the origin inside the lumen you want and it always selects
the same cross-section, even if the plane also cuts through the descending aorta.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv


def plane_mean(mesh, origin, normal, array) -> tuple[float, float, int]:
    """Area-weighted mean of `array` over the lumen cross-section at `origin`."""
    sl = mesh.slice(normal=normal, origin=origin)
    if sl.n_cells == 0:
        raise ValueError(f"Plane at {origin} does not intersect the mesh")
    # Keep only the connected piece nearest the origin. This drops the other vessel.
    sl = sl.connectivity(extraction_mode="closest", closest_point=origin)
    integ = sl.integrate_data()  # same as ParaView's IntegrateVariables
    # print(integ.cell_data.keys(), sl.n_cells, sl.n_lines, sl.n_faces_strict, mesh.n_cells)
    area = float(integ["Area"][0])
    total = float(integ[array][0])
    return total / area, area, sl.n_cells


def main() -> None:
    stiffness_multipliers = [0.5, 0.75, 1.0, 1.25, 1.5]

    plt.style.use(["science", "no-latex"])
    fig, ax = plt.subplots()

    for multiplier in stiffness_multipliers:
        print(f"Checking total pressure drop for stiffness multiplier {multiplier}...")

        input_directory = (
            Path(__file__).parent / f"high_fluid/coarse_mesh/results5_{multiplier}_paraview"
        )

        # Sort by the last number in the file name (1, 2, ..., 10, ... not 1, 10, 100, 2).
        # order matters here!
        def step(f):
            nums = re.findall(r"\d+", Path(f).name)
            return int(nums[-1]) if nums else -1

        pattern = Path(input_directory / f"coarse_spring_results5_{multiplier}-*.vtu")
        files = sorted(
            (str(path) for path in pattern.parent.glob(pattern.name)),
            key=step,
        )
        if not files:
            raise SystemExit(f"No files match {pattern}")
        names = list(PLANES)

        rows = []
        for i, f in enumerate(files):
            mesh = pv.read(f)
            row = {"file": f}
            for name in names:
                p, a, nc = plane_mean(mesh, **PLANES[name], array="P")
                row[f"p_{name}"], row[f"A_{name}"], row[f"ncells_{name}"] = p, a, nc
                if CHECK_PLANES and i == 0:
                    sl = mesh.slice(**PLANES[name]).connectivity(
                        extraction_mode="closest", closest_point=PLANES[name]["origin"]
                    )
                    sl.save(f"check_{name}.vtp")
            row["dP"] = row[f"p_{names[0]}"] - row[f"p_{names[1]}"]
            rows.append(row)
            # print(f"{f}: dP = {row['dP']:.6g}")

        # Warn if the selected area changes a lot between files. With a fixed geometry
        # it should stay constant. With a moving wall it should change smoothly.
        for name in names:
            A = np.array([r[f"A_{name}"] for r in rows])
            if A.max() > 1.2 * A.min():
                print(
                    f"WARNING: area at '{name}' varies {A.min():.4g}-{A.max():.4g}; check selection"
                )

        ax.plot(
            np.arange(0, 0.300001, 0.005),  # time in seconds
            PA2MMHG * np.array([row["dP"] for row in rows]),
            label=f"K={multiplier}x",
        )

    ax.legend()
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("dP [mmHg]")
    plt.savefig(input_directory.parent / "dp_check.pdf", bbox_inches="tight")
    print(f"Wrote {input_directory.parent / 'dp_check.pdf'}")


if __name__ == "__main__":
    # ---- Plane definitions: copy origin/normal from ParaView's Slice panel ----
    PLANES = {
        "inlet": {
            "origin": (5.170524594860423, -172.27392136153173, 505.62997661891376),
            "normal": (-0.5681418319804972, 0.09477072411073327, 0.8174554230081124),
        },  # e.g. ascending aorta
        "outlet": {
            "origin": (3.9274553260958807, -127.46831126029329, 397.23022365629305),
            "normal": (-0.07668664152767693, -0.1101781394641162, -0.9909490080702595),
        },  # e.g. descending aorta
    }
    PA2MMHG = 0.00750062
    # The dP is PLANES[first] - PLANES[second], using the order above.
    CHECK_PLANES = False  # save a .vtp slice for each plane to check selection
    main()
