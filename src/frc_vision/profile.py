from dataclasses import dataclass

import numpy as np
from numpy import float64
from numpy.typing import NDArray

from frc_vision.geometry import TAG_CORNERS_CELLS
from frc_vision.homography import dlt, project_all
from frc_vision.tag_edges import TagEdges


def corner_turns(corners: NDArray[float64]) -> NDArray[float64]:
    """
    2-D cross product of consecutive sides at each corner of a polygon.

    used to ensure the corners are clockwise in the image (TL, TR, BR, BL).
    """
    # the cross product a × b = a_x·b_y − a_y·b_x = |a| |b| sin θ
    # so its sign > 0 is counter-clockwise turn
    e = np.roll(corners, -1, axis=0) - corners  # e_k = c_{k+1} - c_k
    e_next = np.roll(e, -1, axis=0)  # e_{k+1}
    return e[:, 0] * e_next[:, 1] - e[:, 1] * e_next[:, 0]


def h0_from_corners(corners: NDArray[float64]) -> NDArray[float64]:
    """
    initial homography H_0 from 4 image corners, in cell units.

    corners: (4, 2) image corners in px, clockwise in the image (TL, TR, BR, BL), i.e. in the
        same order as TAG_CORNERS_CELLS = (-4,-4), (4,-4), (4,4), (-4,4).

    returns H_cells:
        H_cells maps (X, Y, 1) in cells to pixels, normalised so H_cells[2, 2] = 1.
        G_cells = inv(H_cells) maps pixels to cells. left unnormalised: everything that uses G
        (image lines G^T L, profile directions) doesn't depend on its scale.
    """
    if corners.shape != (4, 2):
        raise ValueError(f"expected (4, 2) corners, got {corners.shape}")

    # check that the cross product of eacah pair of consecutive corners is positive
    # i.e. the corners are clockwise
    turns = corner_turns(corners)
    if not (turns > 0).all():
        raise ValueError(
            f"corners must be clockwise in the image (TL, TR, BR, BL); turns = {turns.round(1)}"
        )

    # compute estimate homography using SVD
    H_raw = dlt(TAG_CORNERS_CELLS, corners)

    # the SVD null vector has an arbitrary scale and sign (h and -h both solve A h = 0).
    # for the true homography K [r1 r2 t] the [2, 2] entry is t_z > 0 (tag in front of the
    # camera), so dividing by it fixes both and makes w = h3 . (X, Y, 1) > 0 on the tag.
    if abs(H_raw[2, 2]) < 1e-12:
        raise ValueError("H[2, 2] is ~0: corners are degenerate or in the wrong order")
    H_cells = H_raw / H_raw[2, 2]

    return H_cells


def image_lines(H: NDArray[float64], L: NDArray[float64]) -> NDArray[float64]:
    """
    maps tag lines to image lines and normalizes them so the dot product between l and (u, v, 1)
    is a distance in px.

    H: homography (cells -> pixels), any scale.
    L: (N, 3) tag lines in cells, one per row, e.g. (1, 0, -k) for X = k.

    returns:
        lines: (N, 3) image lines in px, normalised so the first two entries are unit normal
    """
    # a tag point P on L has L^T P = 0, and P is proportional to H^-1 p (s p = H P, so
    # s H^-1 p = P), so (H^-T L)^T p = 0: the image line is l = H^-T L. with lines stored as
    # rows that is (H^-T L)^T = L^T H^-1, i.e. L @ inv(H).
    lines = np.linalg.solve(H.T, L.T).T
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)


@dataclass(frozen=True)
class ProfileGeometry:
    """one entry per profile; seg says which TagEdges segment it is on."""

    seg: NDArray[np.intp]  # (N,) index into the TagEdges segments
    centers: NDArray[float64]  # (N, 2) px: where each profile is centerd, on the projected edge
    lines: NDArray[float64]  # (N, 3) image line of the profile's edge, normalised (unit normal)
    dirs: NDArray[float64]  # (N, 2) unit profile direction: perpendicular to the edge, white->black


def profile_geometry(
    edges: TagEdges,
    H: NDArray[float64],
    spacing_px: float = 1.0,
) -> ProfileGeometry:
    """
    creates profiles along each projected edge segment, spaced by spacing_px in the image.

    edges: TagEdges for the tag, in cells
    H: homography (cells -> pixels), any scale
    spacing_px: spacing between profiles along the projected edge, in px
    """

    # normalize the homography so H[2, 2] = 1.0. important for sign of the projected lines
    H = H / H[2, 2]  # type: ignore

    # project the segments' lines to the image and normalize them so the first two entries are a
    # unit normal. the third entry is then the signed distance from the origin to the line in px.
    seg_lines = image_lines(H, edges.line)  # (S, 3)
    n = seg_lines[:, :2]

    # the profile direction is perpendicular to the edge, pointing from white to black
    seg_dirs = np.where(edges.white_positive, -1.0, 1.0)[:, None] * n

    # place centers along each projected segment
    a, b = project_all(H, edges.start), project_all(H, edges.end)  # (S, 2) each
    length = np.linalg.norm(b - a, axis=1)
    count = np.floor(length / spacing_px).astype(np.intp)  # profiles per segment

    seg = np.repeat(np.arange(len(count)), count)  # (N,) segment of each profile
    first = np.cumsum(count) - count  # index of each segment's first profile
    i = np.arange(len(seg)) - first[seg]  # position of each profile within its segment
    frac = (i + 0.5) / count[seg]  # fraction of the way from a to b
    centers = a[seg] + frac[:, None] * (b - a)[seg]

    return ProfileGeometry(
        seg=seg.astype(np.intp), centers=centers, lines=seg_lines[seg], dirs=seg_dirs[seg]
    )


# what tag feature in the image is limiting the profile's half width
# i.e. the skewness is causing the profile to hit the corner (i.e. the perpendicular line
# above or below) or the right/left parallel neighbor
HALF_WIDTH_LIMITS = ("corner_lo", "corner_hi", "parallel k-1", "parallel k+1")


def max_half_width(
    edges: TagEdges,
    geom: ProfileGeometry,
    H: NDArray[float64],
    clearance: float = 1.0,
) -> tuple[NDArray[float64], NDArray[np.intp]]:
    """
    returns maximum half width a profile can have before it gets too close to some other edge
    plus or minus the input clearance, in px.

    edges: TagEdges for the tag, in cells
    geom: ProfileGeometry for the tag, in px
    H: homography (cells -> pixels), any scale
    clearance: how much room is needed on each side of the profile, in px

    returns:
        max_hw: (N,) how much room each profile has along its segment, in cells
        limited_by: (N,) index into HALF_WIDTH_LIMITS for why the profile is limited
    """
    L = edges.line  # (S, 3): (L1, L2, -k), with (L1, L2) = (1, 0) for X = k or (0, 1) for Y = k
    one = np.zeros_like(L)
    one[:, 2] = 1.0

    # corners are lattice points where the tag id yields a corner that can be used in dlt
    # end lines are tag lines that meet the profile at start/end corner that could interfere
    # with a profile sample. parallel lines (k-1) and (k+1)are the tag lines of the neighboring
    # cells that could interfere if the tag is far enough away or skewed enough.
    #
    #  (k - 1)  k  (k + 1)
    #     ┆     ●     ┆      ← end line through the start corner
    #     ┆     ┃     ┆
    #     ┆     ┃     ┆
    #     ┆     ●     ┆      ← end line through the end corner
    end_lines = L[:, [1, 0]]
    candidates = np.stack(
        (
            np.column_stack((end_lines, -edges.corner_lo)),
            np.column_stack((end_lines, -edges.corner_hi)),
            L + one,  # X = k - 1: -(k - 1) = -k + 1
            L - one,  # X = k + 1
        ),
        axis=1,
    )  # (S, 4, 3)

    n_seg = len(L)
    img = image_lines(H, candidates.reshape(-1, 3)).reshape(n_seg, 4, 3)[geom.seg]

    center_dist = np.einsum("nkj,nj->nk", img[:, :, :2], geom.centers) + img[:, :, 2]  # (N, 4)
    slope = np.abs(np.einsum("nkj,nj->nk", img[:, :, :2], geom.dirs))  # |d . m|, (N, 4)

    # a profile parallel to a line (slope 0, e.g. a crossing line on a frontal tag) stays at the
    # center's distance all along: no limit if that is >= clearance, unusable if it is not
    margin = np.abs(center_dist) - clearance
    parallel_bound = np.where(margin >= 0, np.inf, -np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        hw_limit = np.where(slope > 1e-12, margin / slope, parallel_bound)

    limited_by = hw_limit.argmin(axis=1)
    max_hw = np.take_along_axis(hw_limit, limited_by[:, None], axis=1)[:, 0]
    return max_hw, limited_by


def min_cell_px(H: NDArray[float64]) -> float:
    """
    returns the smallest cell side in the image, in px, from the homography (cells -> pixels)
    """
    # project every lattice point in the tag onto the image
    g = np.arange(-4.0, 5.0)
    xx, yy = np.meshgrid(g, g)
    uv = project_all(H, np.column_stack((xx.ravel(), yy.ravel()))).reshape(9, 9, 2)

    # compute the distance between neighboring points in the lattice along rows and down columns
    across_x = np.linalg.norm(np.diff(uv, axis=1), axis=-1)  # neighbours along each row
    across_y = np.linalg.norm(np.diff(uv, axis=0), axis=-1)  # neighbours down each column

    # return the smallest distance between any two neighbouring points in the lattice
    return float(min(across_x.min(), across_y.min()))


def choose_half_width(
    H: NDArray[float64],
    large: float = 3.0,
    small: float = 2.0,
    threshold_px: float = 5.0,
) -> float:
    """
    chooses a half-width for the profile based on the size of a cell in the image

    not recommended to profile fewer that 4 px. the find_edge_points function requires at least
    2 pixels on each side of an edge for the crossing AND two pixels on the ends for the light/dark
    levels
    """
    return large if min_cell_px(H) >= threshold_px else small
