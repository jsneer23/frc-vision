"""
How accurate are the edge points from measure_edge_points? (roadmap step 1 check)

for each pose: render tag 7, add sensor noise, plan from a slightly wrong H0 (true corners plus
0.1 px noise, as from the outer-edge refinement), measure edge points, and take each point's
signed perpendicular distance to the TRUE image line of the tag line it carries.

split by outer vs interior edges, by profile half-width (the frame's choice vs forced 2 px), and
by distance from the nearest corner. tells us whether interior edges are as good as outer ones
before step 2 mixes them in one fit.
"""

# %%
import numpy as np
from numpy import float64
from numpy.typing import NDArray

from frc_vision.geometry import TAG_CORNERS_CELLS, C
from frc_vision.homography import make_H, project_all
from frc_vision.profile import EdgePoints, h0_from_corners, image_lines, measure_edge_points
from frc_vision.render import add_noise, compose_frame, render_tag
from frc_vision.tag import generate_tag
from frc_vision.tag_edges import tag_edges

TAG_ID = 7
RUNS = 30  # noisy frames per pose
IMAGE_NOISE = 1.0  # gray levels
CORNER_NOISE = 0.1  # px per coordinate on the corners H0 is built from
NEAR_CORNER_PX = 3.0  # "near a corner": point within this many px of its segment's end

# (label, (roll, pitch, yaw), t in meters)
POSES = [
    ("frontal 1 m", (0, 0, 0), (0.0, 0.0, 1.0)),
    ("yaw 30 + roll 5, 1 m", (5, 0, 30), (0.0, 0.0, 1.0)),
    ("yaw 60, 1 m", (0, 0, 60), (0.0, 0.0, 1.0)),
    ("pitch 40 + yaw 60, 1 m", (0, 40, 60), (0.0, 0.0, 1.0)),
    ("roll 10 + p50 + y60, 1 m", (10, 50, 60), (0.0, 0.0, 1.0)),
    ("off-center, 2 m", (2, 10, -20), (0.3, -0.2, 2.0)),
    ("frontal 3 m", (0, 0, 0), (0.0, 0.0, 3.0)),
    ("frontal 5 m", (0, 0, 0), (0.0, 0.0, 5.0)),
]


def signed_errors(ep: EdgePoints, H_true: NDArray[float64]) -> NDArray[float64]:
    """signed perpendicular distance (px) of each edge point to its true image line."""
    lines = image_lines(H_true, ep.lines)
    return np.einsum("ij,ij->i", lines[:, :2], ep.points) + lines[:, 2]


def corner_px(ep: EdgePoints, H_true: NDArray[float64]) -> NDArray[float64]:
    """distance (px) from each edge point to the nearer end of its segment, in the image."""
    e = tag_edges(TAG_ID)
    a = project_all(H_true, e.start)[ep.seg]
    b = project_all(H_true, e.end)[ep.seg]
    return np.minimum(np.linalg.norm(ep.points - a, axis=1), np.linalg.norm(ep.points - b, axis=1))


def stats(d: NDArray[float64]) -> str:
    """bias (mean), RMS and 95th percentile of |d|, or blanks if there are no points."""
    if len(d) == 0:
        return f"{'-':>6} {'-':>6} {'-':>6}"
    return f"{d.mean():+6.3f} {np.sqrt((d**2).mean()):6.3f} {np.percentile(np.abs(d), 95):6.3f}"


# %%
rng = np.random.default_rng(2791)
edges = tag_edges(TAG_ID)
cells = generate_tag(TAG_ID)
is_outer = np.abs(edges.k) == 4  # per segment

print(f"tag {TAG_ID}, {RUNS} frames per pose, noise {IMAGE_NOISE} gray levels, ")
print(f"H0 from true corners + {CORNER_NOISE} px noise. columns per group: bias, RMS, p95 |d| (px)")
print(
    f"{'pose':<26}{'hw':>3}{'pts':>6}  {'outer':^20}  {'interior':^20}  "
    f"{'interior near corner':^20}  {'interior, hw 2':^20}"
)
for name, angles, t in POSES:
    H_m = make_H(*angles, t=np.array(t))  # meters, for the renderer
    H_true = H_m @ np.diag([C, C, 1.0])
    H_true = H_true / H_true[2, 2]
    frame = compose_frame([render_tag(H_m, cells)])
    corners_true = project_all(H_true, TAG_CORNERS_CELLS)

    d_out, d_in, d_near, d_in2 = [], [], [], []
    n_pts, hw = 0, 0.0
    for _ in range(RUNS):
        noisy = add_noise(frame, sigma=IMAGE_NOISE, rng=rng)
        H0 = h0_from_corners(corners_true + rng.normal(0.0, CORNER_NOISE, size=(4, 2)))

        ep = measure_edge_points(noisy, edges, H0)
        d = signed_errors(ep, H_true)
        outer = is_outer[ep.seg]
        near = corner_px(ep, H_true) < NEAR_CORNER_PX
        d_out.append(d[outer])
        d_in.append(d[~outer])
        d_near.append(d[~outer & near])
        n_pts += len(d)
        hw = ep.half_width

        # same frame with short profiles, to see whether hw 2 adds bias
        ep2 = measure_edge_points(noisy, edges, H0, half_width=2.0)
        d_in2.append(signed_errors(ep2, H_true)[~is_outer[ep2.seg]])

    print(
        f"{name:<26}{hw:3.0f}{n_pts // RUNS:6d}  {stats(np.concatenate(d_out))}  "
        f"{stats(np.concatenate(d_in))}  {stats(np.concatenate(d_near))}  "
        f"{stats(np.concatenate(d_in2))}"
    )
