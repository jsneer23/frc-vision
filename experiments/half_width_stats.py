"""
How much does a fixed profile half-width cost? (roadmap step 1 d)

for each pose: profiles placed every ~1 px along the projected edge segments, the fraction
whose max_hw is >= hw for a few hw values, the per-frame choice, and what limits the profiles
that fail at hw = 3. uses the true homography: planning only needs H0 to
~0.3 px, which doesn't change these numbers meaningfully.
"""

# %%
import numpy as np

from frc_vision.geometry import C
from frc_vision.homography import make_H, project_all
from frc_vision.profile import (
    HALF_WIDTH_LIMITS,
    choose_half_width,
    max_half_width,
    min_cell_px,
    profile_geometry,
)
from frc_vision.tag_edges import tag_edges

TAG_ID = 7
HALF_WIDTHS = [2.0, 3.0, 4.0]
CHECK_HW = 3.0

# (label, (roll, pitch, yaw), t in meters)
POSES = [
    ("frontal 1 m", (0, 0, 0), (0.0, 0.0, 1.0)),
    ("frontal 3 m", (0, 0, 0), (0.0, 0.0, 3.0)),
    ("frontal 5 m", (0, 0, 0), (0.0, 0.0, 5.0)),
    ("yaw 60, 1 m", (0, 0, 60), (0.0, 0.0, 1.0)),
    ("pitch 40 + yaw 60, 1 m", (0, 40, 60), (0.0, 0.0, 1.0)),
    ("roll 10 + p50 + y60, 1 m", (10, 50, 60), (0.0, 0.0, 1.0)),
    ("roll 10 + p50 + y60, 3 m", (10, 50, 60), (0.0, 0.0, 3.0)),
    ("off-center, 2 m", (2, 10, -20), (0.3, -0.2, 2.0)),
]

e = tag_edges(TAG_ID)
header = "".join(f"hw {hw:.0f}".rjust(8) for hw in HALF_WIDTHS)
print(f"tag {TAG_ID}, {len(e.line)} edge segments, profiles every ~1 px. fraction kept by hw")
print(
    f"{'pose':<26}{'px/cell':>8}{'min side':>9}{'placed':>8}{header}  chosen"
    "     limited by (hw 3 fails)"
)
for name, angles, t in POSES:
    H = make_H(*angles, t=np.array(t)) @ np.diag([C, C, 1.0])
    H_cells = H / H[2, 2]
    geom = profile_geometry(e, H_cells)
    max_hw, limited_by = max_half_width(e, geom, H_cells)

    # size of a cell in the image at the tag center, measured by projection: project the 1x1
    # cell square around (0, 0) and take sqrt of its image area (shoelace formula)
    sq = project_all(H_cells, np.array([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]))
    area = 0.5 * abs(
        np.dot(sq[:, 0], np.roll(sq[:, 1], -1)) - np.dot(sq[:, 1], np.roll(sq[:, 0], -1))
    )
    px_per_cell = area**0.5
    kept = "".join(f"{(max_hw >= hw).mean():8.0%}" for hw in HALF_WIDTHS)

    fail = max_hw < CHECK_HW
    counts = np.bincount(limited_by[fail], minlength=len(HALF_WIDTH_LIMITS))
    corner = counts[:2].sum() / max(fail.sum(), 1)
    parallel = counts[2:].sum() / max(fail.sum(), 1)
    hw = choose_half_width(H_cells)
    chosen = f"{hw:.0f}: {(max_hw >= hw).sum():4d} ({(max_hw >= hw).mean():4.0%})"
    print(
        f"{name:<26}{px_per_cell:8.1f}{min_cell_px(H_cells):9.1f}{len(max_hw):8d}{kept}  {chosen}"
        f"   corner {corner:4.0%}, parallel {parallel:4.0%}"
    )
