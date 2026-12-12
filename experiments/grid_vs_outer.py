"""
Does fitting every edge beat fitting the 4 outer edges?
"""

# %%
import numpy as np

from frc_vision.corner_homography import fit_corner_homography
from frc_vision.inside_edges_homography import (
    _fit_gauss_newton_homography,  # type: ignore
    svd_homography,
)
from frc_vision.least_squares import fit_sides, intersect_sides
from frc_vision.profile import edge_profiles, find_edge_points, measure_edge_points
from frc_vision.render import add_noise, compose_frame, make_H, project_all, render_tag
from frc_vision.tag import generate_tag
from frc_vision.tag_edges import tag_edges
from frc_vision.tag_geometry import TAG_CORNERS_CELLS, C

TAG_ID = 7
RUNS = 50
IMAGE_NOISE = 1.0  # gray levels
ROUGH_NOISE = 1.0  # px per coordinate on the starting corners

# (label, (roll, pitch, yaw), t in meters)
POSES = [
    ("frontal 1 m (pixel-aligned)", (0, 0, 0), (0.0, 0.0, 1.0)),
    ("roll 2, 1 m", (2, 0, 0), (0.0, 0.0, 1.0)),
    ("yaw 30 + roll 5, 1 m", (5, 0, 30), (0.0, 0.0, 1.0)),
    ("yaw 60, 1 m", (0, 0, 60), (0.0, 0.0, 1.0)),
    ("pitch 40 + yaw 60, 1 m", (0, 40, 60), (0.0, 0.0, 1.0)),
    ("roll 10 + p50 + y60, 1 m", (10, 50, 60), (0.0, 0.0, 1.0)),
    ("off-center, 2 m", (2, 10, -20), (0.3, -0.2, 2.0)),
    ("roll 3, 3 m", (3, 0, 0), (0.0, 0.0, 3.0)),
    ("roll 3, 5 m", (3, 0, 0), (0.0, 0.0, 5.0)),
]


def rms(err: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(err))))


# %%
rng = np.random.default_rng(2791)
edges = tag_edges(TAG_ID)
cells = generate_tag(TAG_ID)

print(f"tag {TAG_ID}, {RUNS} frames per pose. corner RMS error vs truth (px)")
print(
    f"{'pose':<30}{'orig':>9}{'outer lin':>11}{'outer GN':>10}"
    f"{'full lin':>10}{'full GN':>9}{'pts':>6}"
)
for name, angles, t in POSES:
    H_m = make_H(*angles, t=np.array(t))  # meters, for the renderer
    H_true = H_m @ np.diag([C, C, 1.0])
    H_true = H_true / H_true[2, 2]
    corners_true = project_all(H_true, TAG_CORNERS_CELLS)
    frame = compose_frame([render_tag(H_m, cells)])

    errs: dict[str, list[float]] = {k: [] for k in ("orig", "outer", "outer_gn", "full", "full_gn")}
    n_pts = 0
    for _ in range(RUNS):
        noisy = add_noise(frame, sigma=IMAGE_NOISE, rng=rng)
        rough = corners_true + rng.normal(0.0, ROUGH_NOISE, size=(4, 2))

        # orig: outer edges, one TLS line per side
        samples, profiles, _ = edge_profiles(noisy, rough)
        side_points, valid = find_edge_points(samples, profiles)
        side_lines, _, _ = fit_sides(side_points, valid)
        outer_corners = intersect_sides(side_lines)
        H0 = fit_corner_homography(noisy, outer_corners)

        # step 1 + 2: every edge, joint linear fit
        ep = measure_edge_points(noisy, edges, H0)
        outer = np.abs(ep.lines[:, 2]) == 4
        fits = {
            "outer": svd_homography(ep.points[outer], ep.lines[outer]),
            "outer_gn": _fit_gauss_newton_homography(ep.points[outer], ep.lines[outer])[0],
            "full": svd_homography(ep.points, ep.lines),
            "full_gn": _fit_gauss_newton_homography(ep.points, ep.lines)[0],
        }
        errs["orig"].extend(np.linalg.norm(outer_corners - corners_true, axis=1))
        for key, H in fits.items():
            corners = project_all(H, TAG_CORNERS_CELLS)
            errs[key].extend(np.linalg.norm(corners - corners_true, axis=1))
        n_pts += len(ep.points)

    cols = "".join(
        f"{rms(errs[k]):{w}.3f}"
        for k, w in (("orig", 9), ("outer", 11), ("outer_gn", 10), ("full", 10), ("full_gn", 9))
    )
    print(f"{name:<30}{cols}{n_pts // RUNS:6d}")
