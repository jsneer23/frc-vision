from dataclasses import dataclass

import cv2
import numpy as np
from numpy import float64
from numpy.typing import NDArray

from frc_vision.edge_profiles import find_edge_points
from frc_vision.geometry import TAG_CORNERS_CELLS
from frc_vision.homography import dlt, project_all
from frc_vision.render import Patch
from frc_vision.tag_edges import TagEdges


def corner_turns(corners: NDArray[float64]) -> NDArray[float64]:
    """
    2-D cross product of consecutive sides at each corner of a polygon.

    used to ensure the corners are clockwise in the image (TL, TR, BR, BL).
    entry k is the turn at corner k + 1.
    """
    # the cross product a × b = a_x·b_y − a_y·b_x = |a| |b| sin θ, so its sign is the direction
    # of the turn from a to b. with y up a positive sign is counter-clockwise, but image v points
    # down, which mirrors the picture: here a positive sign is a clockwise turn on screen.
    e = np.roll(corners, -1, axis=0) - corners  # e_k = c_{k+1} - c_k
    e_next = np.roll(e, -1, axis=0)  # e_{k+1}
    return e[:, 0] * e_next[:, 1] - e[:, 1] * e_next[:, 0]


def h0_from_corners(corners: NDArray[float64]) -> NDArray[float64]:
    """
    initial homography H_0 from 4 image corners, in cell units.

    corners: (4, 2) image corners in px, clockwise in the image (TL, TR, BR, BL), i.e. in the
        same order as TAG_CORNERS_CELLS = (-4,-4), (4,-4), (4,4), (-4,4).

    returns H_cells: maps (X, Y, 1) in cells to pixels, normalized so H_cells[2, 2] = 1.
    """
    if corners.shape != (4, 2):
        raise ValueError(f"expected (4, 2) corners, got {corners.shape}")

    # check that the turn at every corner is positive, i.e. the corners go clockwise. this
    # catches mirrored and bow-tie orders, but not a cyclic shift (a 90° rotation)
    turns = corner_turns(corners)
    if not (turns > 0).all():
        raise ValueError(
            f"corners must be clockwise in the image (TL, TR, BR, BL); turns = {turns.round(1)}"
        )

    # estimate the homography with the DLT (SVD null vector)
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
        lines: (N, 3) image lines in px, normalized so the first two entries are a unit normal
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
    centers: NDArray[float64]  # (N, 2) px: where each profile is centered, on the projected edge
    lines: NDArray[float64]  # (N, 3) image line of the profile's edge, normalized (unit normal)
    dirs: NDArray[float64]  # (N, 2) unit profile direction: perpendicular to the edge, white->black


def profile_geometry(
    edges: TagEdges,
    H: NDArray[float64],
    spacing_px: float = 1.0,
) -> ProfileGeometry:
    """
    creates profiles along each projected edge segment, about spacing_px apart in the image.

    edges: TagEdges for the tag, in cells
    H: homography (cells -> pixels), any scale or sign
    spacing_px: smallest spacing between profiles along the projected edge, in px. a segment
        L px long gets floor(L / spacing_px) profiles at its (i + 0.5) / n positions, so the
        actual gap is L / n, between spacing_px and 2 * spacing_px.
    """

    # normalize the homography so H[2, 2] = 1. this fixes its sign as well as its scale, so
    # w = h3 . (X, Y, 1) > 0 on the tag, which the profile directions below rely on
    Hn = H / H[2, 2]

    # project the segments' lines to the image and normalize them so the first two entries are a
    # unit normal. the third entry is then the signed distance from the origin to the line in px.
    seg_lines = image_lines(Hn, edges.line)  # (S, 3)
    n = seg_lines[:, :2]

    # the profile direction is perpendicular to the edge, pointing from white to black.
    # for a tag point P with image p, l . p = (L . P) / w, and w > 0, so the + side of each image
    # line is the + side of its tag line. white on + means n points to white, so d = -n.
    seg_dirs = np.where(edges.white_positive, -1.0, 1.0)[:, None] * n

    # place centers along each projected segment
    a, b = project_all(Hn, edges.start), project_all(Hn, edges.end)  # (S, 2) each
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


# which line limits a profile's half-width; max_half_width's `limited_by` indexes into this.
# corner_lo / corner_hi: the end line through the segment's start / end corner, where another
# edge meets it. parallel k-1 / k+1: the grid line one cell to either side of the segment.
HALF_WIDTH_LIMITS = ("corner_lo", "corner_hi", "parallel k-1", "parallel k+1")


def max_half_width(
    edges: TagEdges,
    geom: ProfileGeometry,
    H: NDArray[float64],
    clearance: float = 1.0,
) -> tuple[NDArray[float64], NDArray[np.intp]]:
    """
    largest half-width each profile can have without either end coming within `clearance` px
    of another edge line. keep a profile if max_hw >= the frame's half-width.

    edges: TagEdges for the tag, in cells
    geom: ProfileGeometry for the tag, in px
    H: homography (cells -> pixels), any scale or sign
    clearance: smallest allowed gap between either end of a profile and any other edge line, px

    returns:
        max_hw: (N,) largest half-width per profile, in px, measured along the profile (across
            its edge). negative: the center itself is within clearance of another line.
        limited_by: (N,) index into HALF_WIDTH_LIMITS: which line set max_hw
    """
    L = edges.line  # (S, 3): (L1, L2, -k), with (L1, L2) = (1, 0) for X = k or (0, 1) for Y = k

    # end lines are the tag lines through the segment's start and end corners, perpendicular to
    # it: another edge meets the segment there. parallel lines k - 1 and k + 1 are the grid lines
    # one cell to either side, where a neighboring parallel edge may be. profiles near a corner
    # can reach an end line (more so on skewed tags); long profiles on small cells can reach a
    # parallel line.
    #
    #  (k - 1)  k  (k + 1)
    #     ┆     ●     ┆      ← end line through the start corner
    #     ┆     ┃     ┆
    #     ┆     ┃     ┆
    #     ┆     ●     ┆      ← end line through the end corner
    end_normal = L[:, [1, 0]]  # swap (1, 0) <-> (0, 1): end lines are perpendicular to L
    shift = np.array([0.0, 0.0, 1.0])  # adding it to (L1, L2, -k) moves the line to k - 1
    candidates = np.stack(
        (
            np.column_stack((end_normal, -edges.corner_lo)),
            np.column_stack((end_normal, -edges.corner_hi)),
            L + shift,  # X = k - 1: -(k - 1) = -k + 1
            L - shift,  # X = k + 1
        ),
        axis=1,
    )  # (S, 4, 3): the same four lines serve every profile on a segment

    n_seg = len(L)
    img = image_lines(H, candidates.reshape(-1, 3)).reshape(n_seg, 4, 3)[geom.seg]

    center_dist = np.einsum("nkj,nj->nk", img[:, :, :2], geom.centers) + img[:, :, 2]  # (N, 4)
    slope = np.abs(np.einsum("nkj,nj->nk", img[:, :, :2], geom.dirs))  # |d . m|, (N, 4)

    # a profile parallel to a line (slope 0, e.g. an end line on a frontal tag) stays at the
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
    returns the smallest cell side in the image, in px, from the homography (cells -> pixels).

    measures side lengths, not the perpendicular gap between neighboring lines. on a skewed tag
    the cells are parallelograms and the gap is shorter by about cos(skew).
    """
    # project every lattice point in the tag onto the image
    g = np.arange(-4.0, 5.0)
    xx, yy = np.meshgrid(g, g)
    uv = project_all(H, np.column_stack((xx.ravel(), yy.ravel()))).reshape(9, 9, 2)

    # compute the distance between neighboring points in the lattice along rows and down columns
    side_x = np.linalg.norm(np.diff(uv, axis=1), axis=-1)  # (X, Y) -> (X + 1, Y), (9, 8)
    side_y = np.linalg.norm(np.diff(uv, axis=0), axis=-1)  # (X, Y) -> (X, Y + 1), (8, 9)

    # return the smallest distance between any two neighboring points in the lattice
    return float(min(side_x.min(), side_y.min()))


def choose_half_width(
    H: NDArray[float64],
    large: float = 3.0,
    small: float = 2.0,
    threshold_px: float = 5.0,
) -> float:
    """
    chooses one profile half-width for the whole frame, from the smallest cell side.

    a profile with half-width hw needs about hw + 1 px to the next parallel line, so 3 px
    profiles stop fitting once cells shrink to ~4 px. below threshold_px use the short ones.
    don't go below 2 px (4 px total): find_edge_points averages the first and last 1 px for the
    white and black levels, and the edge itself ramps over about +-1 px, so each half needs ~2 px.
    """
    return large if min_cell_px(H) >= threshold_px else small


def sample_profiles(
    img: Patch,
    centers: NDArray[float64],
    dirs: NDArray[float64],
    half_width: float,
    step_px: float = 0.25,
) -> tuple[NDArray[float64], NDArray[float64]]:
    """
    reads the image along each profile: from center - half_width * dir to center + half_width *
    dir, every step_px, with bilinear interpolation.

    img: image or patch to sample; (u0, v0) says where its pixel [0, 0] sits in the full image
    centers: (N, 2) profile centers in full-image px
    dirs: (N, 2) unit profile directions (white -> black for find_edge_points)
    half_width: how far each profile reaches either side of its center, in px
    step_px: spacing of the samples along each profile, in px

    returns:
        samples: (N, M, 2) full-image (u, v) of each sample, M = 2 * half_width / step_px + 1
        values: (N, M) image brightness at each sample
    """
    s = np.arange(-half_width, half_width + step_px / 2, step_px)  # (M,); + step/2 keeps the end
    samples = centers[:, None, :] + s[None, :, None] * dirs[:, None, :]  # (N, M, 2)
    if len(samples) == 0:
        return samples, np.empty((0, len(s)))

    # cv2.remap takes the u and v coordinates as two separate maps, relative to pixels[0, 0], so
    # subtract the patch offset. the maps can have any 2-D shape: (N, M) gives one row per profile.
    map_u = (samples[..., 0] - img.u0).astype(np.float32)
    map_v = (samples[..., 1] - img.v0).astype(np.float32)

    # outside the image remap quietly returns 0, which would look like a dark edge. refuse instead.
    h, w = img.pixels.shape
    inside = (map_u >= 0) & (map_u <= w - 1) & (map_v >= 0) & (map_v <= h - 1)
    if not inside.all():
        raise ValueError(f"{int((~inside).sum())} profile samples fall outside the image")

    values = cv2.remap(img.pixels.astype(np.float32), map_u, map_v, cv2.INTER_LINEAR)
    return samples, values.astype(float64)


@dataclass(frozen=True)
class EdgePoints:
    """edge points measured in the image, each with the tag line it lies on."""

    points: NDArray[float64]  # (K, 2) px: where each profile crossed its edge
    lines: NDArray[float64]  # (K, 3) tag line (cells) each point lies on: L . (X, Y, 1) = 0
    seg: NDArray[np.intp]  # (K,) index into the TagEdges segments
    half_width: float  # profile half-width used for this frame, px
    n_planned: int  # profiles placed along the segments
    n_sampled: int  # profiles that passed max_half_width and were sampled


def measure_edge_points(
    img: Patch,
    edges: TagEdges,
    H: NDArray[float64],
    spacing_px: float = 1.0,
    clearance: float = 1.0,
    half_width: float | None = None,
) -> EdgePoints:
    """
    finds edge points along every visible edge of a tag (roadmap step 1).

    places profiles about spacing_px apart along each projected edge segment, keeps the ones
    that fit (max_half_width >= half_width), reads the image along them and finds where each
    crosses its edge. each point keeps its tag line, which is what the joint fit needs.

    img: image or patch containing the tag
    edges: TagEdges for the tag's ID
    H: homography (cells -> pixels), e.g. H0 from h0_from_corners; any scale or sign
    spacing_px: smallest spacing between profiles, px
    clearance: smallest gap between a profile's ends and any other edge line, px
    half_width: profile half-width in px; None picks it from the cell size (choose_half_width)
    """
    geom = profile_geometry(edges, H, spacing_px)
    hw = choose_half_width(H) if half_width is None else half_width

    max_hw, _ = max_half_width(edges, geom, H, clearance)
    keep = max_hw >= hw

    samples, values = sample_profiles(img, geom.centers[keep], geom.dirs[keep], hw)
    points, valid = find_edge_points(samples, values)

    seg = geom.seg[keep][valid]
    return EdgePoints(
        points=points[valid],
        lines=edges.line[seg],
        seg=seg,
        half_width=hw,
        n_planned=len(geom.seg),
        n_sampled=int(keep.sum()),
    )
