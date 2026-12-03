"""
How accurate is H0, and how accurate does it need to be? (roadmap step 1a, steps 6-7)

cell 1: corner noise -> H0 error at points inside and outside the black square
cell 2: the real chain, rough corners -> outer-edge refinement -> H0
"""

# %%
import numpy as np
from numpy import float64
from numpy.typing import NDArray

from frc_vision.edge_profiles import edge_profiles, find_edge_points
from frc_vision.geometry import TAG_CORNERS_M, C
from frc_vision.homography import make_H, project_all
from frc_vision.least_squares import fit_sides, intersect_sides
from frc_vision.profile import h0_from_corners
from frc_vision.render import add_noise, compose_frame, render_tag
from frc_vision.tag import generate_tag

# (label, (roll, pitch, yaw), t)
POSES = [
    ("frontal", (0, 0, 0), (0.0, 0.0, 1.0)),
    ("yaw 60", (0, 0, 60), (0.0, 0.0, 1.0)),
    ("pitch 50", (0, 50, 0), (0.0, 0.0, 1.0)),
    ("both + roll", (5, 30, 40), (0.0, 0.0, 1.5)),
    ("off-centre", (2, 10, -20), (0.3, -0.2, 2.0)),
]

# test points in cells: centre, interior, a corner (for reference), outside the black square
POINTS = np.array([(0.0, 0.0), (3.0, -2.0), (4.0, 4.0), (4.9, 0.0)])
LABELS = ["(0, 0)", "(3, -2)", "(4, 4) corner", "(4.9, 0) outside"]


def point_errors(H_cells: NDArray[float64], H_true: NDArray[float64]) -> NDArray[float64]:
    """pixel distance between where H_cells and the truth put each test point."""
    return np.linalg.norm(project_all(H_cells, POINTS) - project_all(H_true, POINTS * C), axis=1)


def print_table(title: str, errors: NDArray[float64]) -> None:
    """errors: (trials, points). prints RMS and 95th percentile per point."""
    rms = np.sqrt((errors**2).mean(axis=0))
    p95 = np.percentile(errors, 95, axis=0)
    print(title)
    for label, r, p in zip(LABELS, rms, p95, strict=True):
        print(f"  {label:<18} RMS {r:.3f} px   p95 {p:.3f} px")


# %% cell 1: 0.1 px Gaussian noise on each corner coordinate
# note: 0.1 px per coordinate is 0.1 * sqrt(2) = 0.141 px RMS as a 2-D distance
SIGMA = 0.1
TRIALS = 1000
rng = np.random.default_rng(2791)

for name, angles, t in POSES:
    H_true = make_H(*angles, t=np.array(t))
    corners_true = project_all(H_true, TAG_CORNERS_M)

    errors = np.empty((TRIALS, len(POINTS)))
    for i in range(TRIALS):
        corners = corners_true + rng.normal(0.0, SIGMA, size=(4, 2))
        H_cells = h0_from_corners(corners)
        errors[i] = point_errors(H_cells, H_true)

    print_table(f"{name}: corner noise sigma = {SIGMA} px per coordinate", errors)

# %% cell 2: rough corners (~1 px off) -> outer-edge refinement -> H0
ROUGH_SIGMA = 1.0  # px per coordinate, roughly what a detector gives
IMAGE_NOISE = 1.0  # grey levels
TAG_ID = 7
RUNS = 50
rng = np.random.default_rng(2791)
cells = generate_tag(TAG_ID)

for name, angles, t in POSES:
    H_true = make_H(*angles, t=np.array(t))
    corners_true = project_all(H_true, TAG_CORNERS_M)
    frame = compose_frame([render_tag(H_true, cells)])  # render once per pose

    errors = np.empty((RUNS, len(POINTS)))
    corner_err = np.empty((RUNS, 4))
    for i in range(RUNS):
        noisy = add_noise(frame, sigma=IMAGE_NOISE, rng=rng)
        rough = corners_true + rng.normal(0.0, ROUGH_SIGMA, size=(4, 2))

        samples, profiles, _ = edge_profiles(noisy, rough)
        points, valid = find_edge_points(samples, profiles)
        lines, _, _ = fit_sides(points, valid)
        refined = intersect_sides(lines)

        H_cells = h0_from_corners(refined)
        errors[i] = point_errors(H_cells, H_true)
        corner_err[i] = np.linalg.norm(refined - corners_true, axis=1)

    rms_corner = np.sqrt((corner_err**2).mean())
    print_table(f"{name}: real chain (refined corners RMS {rms_corner:.3f} px)", errors)
