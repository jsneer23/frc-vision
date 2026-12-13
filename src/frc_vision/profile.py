from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy import bool_, float64
from numpy.typing import NDArray

from frc_vision.render import project_all

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from frc_vision.render import Patch
    from frc_vision.tag_edges import TagEdges


def edge_profiles(
    img: Patch,
    corners: NDArray[float64],
    n_samples: int = 20,
    brightness_profile_px: float = 6.0,
    corner_margin: float = 5.0,
    step_px: float = 0.25,
) -> tuple[NDArray[float64], NDArray[float64], NDArray[float64]]:
    """
    img: an image, or subset of an image
    corners: (4, 2) array of rough corner locations estimate in pixels, clockwise from top-left
    n_samples: number of samples along each edge to take brightness profiles
    brightness_profile_px: how far to sample brightness profile (px) (orthogonal to tag edge)
    corner_margin: margin away from each corner point before profile begins
    step_px: step size in pixels to take along the brightness profile

    returns:
        samples: (4, n_samples, n_steps, 2) array of pixel locations of each sample
        profiles: (4, n_samples, n_steps) array of brightness values at each sample
        s: (n_steps,) array of step locations along the profile (px)
    """

    if brightness_profile_px > 12.0:
        # TODO: dynamically adjust this limit
        raise ValueError(
            f"brightness_profile_px={brightness_profile_px} exceeds 12 px; a wider profile can "
            "reach past the black border into interior cells"
        )

    half_profile = brightness_profile_px / 2.0

    starts = corners
    ends = np.roll(corners, -1, axis=0)  # rotate corner indices to 1, 2, 3, 0

    # generate sample points for brightness profile
    u = np.linspace(0, 1, n_samples)  # generate N equally spaced samples for each line along (0, 1)

    # scale vector u to each line length
    # #general way to scale vector u from a to b is t = a + u * (b − a)
    # we have: (b − a) = (1 − m/L) − m/L = 1 − 2m/L
    # therefore t = m/L + u * (1 − 2m/L)
    L = np.linalg.norm(ends - starts, axis=1)  # length of each tag border line
    m = half_profile + corner_margin  # margin from each corner (px) for profile
    t = (m / L)[:, None] + u[None, :] * (1 - 2 * m / L)[:, None]
    # same formula as above: points = start + t * (end − start)
    pts = starts[:, None, :] + t[:, :, None] * (ends - starts)[:, None, :]

    # generate unit length lines for brightness profile orthogonal to estimated corner lines
    d = ends - starts  # tag border directions
    n = np.column_stack((-d[:, 1], d[:, 0]))  # rotate directions 90°
    n /= np.linalg.norm(n, axis=1, keepdims=True)  # normalize to unit length

    # create brightness sample lines that are -3 to 3 pixels long along the tag borders
    s = np.arange(
        -half_profile, half_profile + step_px / 2, step_px
    )  # + step/2 includes final pixel
    # samples has 4 axes
    # axis  size
    #  0     4          - which side of the tag (top, right, bottom, left)
    #  1     n_samples  - which sample profile location
    #  2     step       - which step along the edge (measured in 0.25px from -3 to 3)
    #  3	 2	        - which coordinate: 0 = u, 1 = v
    samples = pts[:, :, None, :] + s[None, None, :, None] * n[:, None, None, :]

    # compute brightness profile (i.e. places image pixel value at each point in samples)
    # cv2.remap needs the u and v coordinates separately. it also needs (u0, v0) to be (0,0)
    # so we need to subtract out start location if we're passed a patch not a full image
    map_u = (samples[..., 0] - img.u0).reshape(-1, len(s)).astype(np.float32)
    map_v = (samples[..., 1] - img.v0).reshape(-1, len(s)).astype(np.float32)
    img32 = img.pixels.astype(np.float32)
    prof = cv2.remap(img32, map_u, map_v, cv2.INTER_LINEAR)
    # profiles[k, i, j] is the brightness at the point samples[k, i, j]
    # samples is the (u,v) pixel location of said point
    profiles = prof.reshape(4, n_samples, len(s)).astype(np.float64)

    return samples, profiles, s


def find_edge_points(
    samples: NDArray[float64],
    profiles: NDArray[float64],
    n_level: int = 4,
    min_contrast: float = 10.0,
) -> tuple[NDArray[float64], NDArray[bool_]]:
    """
    finds where each brightness profile crosses halfway between its light and dark levels.
    every profile must run from white to black (light end first).

    samples: (..., n_steps, 2) pixel locations of each sample, e.g. (4, n_samples, n_steps, 2)
        from edge_profiles or (N, n_steps, 2) from profile.sample_profiles
    profiles: (..., n_steps) brightness values at each sample
    n_level: number of samples at each end of the profile used for the light and dark levels
        (4 samples at 0.25 px steps = 1 px)
    min_contrast: minimum difference between light and dark levels to consider a valid edge

    returns:
        points: (..., 2) edge pixel location from each profile
        valid: (...) boolean array indicating which profiles found a valid edge
    """

    # compute light and dark levels from the ends of each profile
    light = profiles[..., :n_level].mean(axis=-1)
    dark = profiles[..., -n_level:].mean(axis=-1)
    # compute halfway level used to determine edge
    mid = (light + dark) / 2

    # compute first step at or below the midpoint
    below = profiles <= mid[..., None]
    j = np.argmax(below, axis=-1)  # argmax of a boolean array is index of the first True
    found = below.any(axis=-1) & (j > 0)  # bool array for each profile checking midpoint found
    j = np.maximum(j, 1)  # keep j-1 and j valid even where nothing was found

    # find the brightness of the pixels just below and just above the midpoint
    p0 = np.take_along_axis(profiles, (j - 1)[..., None], axis=-1)[..., 0]
    p1 = np.take_along_axis(profiles, j[..., None], axis=-1)[..., 0]

    # calculate the fractional distance between j-1 pixel and j pixel where midpoint falls
    frac = (p0 - mid) / np.where(p0 != p1, p0 - p1, 1.0)  # how far from step j-1 to step j

    # interpolate the (u, v) position of the midpoint
    x0 = np.take_along_axis(samples, (j - 1)[..., None, None], axis=-2)[..., 0, :]
    x1 = np.take_along_axis(samples, j[..., None, None], axis=-2)[..., 0, :]
    points = x0 + frac[..., None] * (x1 - x0)

    valid = found & (light - dark > min_contrast)

    return points, valid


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
    dirs: NDArray[float64]  # (K, 2) unit profile direction of each point, white -> black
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
    finds edge points along every visible edge of a tag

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
        dirs=geom.dirs[keep][valid],
        lines=edges.line[seg],
        seg=seg,
        half_width=hw,
        n_planned=len(geom.seg),
        n_sampled=int(keep.sum()),
    )


def main() -> None:
    from matplotlib import pyplot as plt

    from frc_vision.render import add_noise, compose_frame, make_H, project_all, render_tag
    from frc_vision.tag import generate_tag
    from frc_vision.tag_geometry import S

    rng = np.random.default_rng(2791)
    cells = generate_tag(7)
    H_true = make_H(30, 5, 1)
    patch = render_tag(H_true, cells, F=16)
    frame = compose_frame([patch])
    noisy = add_noise(frame, sigma=1.0, rng=np.random.default_rng())

    border = np.array([(-S, -S), (S, -S), (S, S), (-S, S)])
    true_corners = project_all(H_true, border)
    est_corners = true_corners + rng.normal(0.0, 1.0, size=(4, 2))

    samples, profiles, s = edge_profiles(noisy, est_corners)

    points, valid = find_edge_points(samples, profiles)

    # plot
    starts_ = samples[:, :, 0, :].reshape(-1, 2)
    ends_ = samples[:, :, -1, :].reshape(-1, 2)

    _, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11, 5))
    pad = 20
    xlim = (true_corners[:, 0].min() - pad, true_corners[:, 0].max() + pad)
    ylim = (true_corners[:, 1].max() + pad, true_corners[:, 1].min() - pad)
    box_aspect = (ylim[0] - ylim[1]) / (xlim[1] - xlim[0])  # height / width of the image view

    ax1.imshow(noisy.pixels, cmap="gray", vmin=0, vmax=255)
    profile_lines = ax1.plot(
        [starts_[:, 0], ends_[:, 0]], [starts_[:, 1], ends_[:, 1]], c="orange", lw=0.8
    )
    profile_lines[0].set_label("profiles")  # 80 lines: label only one so the legend lists it once
    ax1.scatter(starts_[:, 0], starts_[:, 1], s=4, c="yellow", label="profile start (outside)")
    ax1.scatter(
        est_corners[:, 0], est_corners[:, 1], s=30, marker="x", c="red", label="rough corners"
    )
    ax1.scatter(
        true_corners[:, 0], true_corners[:, 1], s=30, marker="+", c="blue", label="true corners"
    )
    pad = 20
    ax1.set_xlim(true_corners[:, 0].min() - pad, true_corners[:, 0].max() + pad)
    ax1.set_ylim(true_corners[:, 1].max() + pad, true_corners[:, 1].min() - pad)
    ax1.set_aspect("equal")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.set_title("brightness profiles across each edge")
    ax1.set_xlabel("u (px)")
    ax1.set_ylabel("v (px)")

    ax2.plot(s, profiles[0, :5].T, label=[f"profile {i}" for i in range(5)])
    ax2.legend(fontsize=8)
    ax2.set_box_aspect(box_aspect)
    ax2.set_title("brightness across the edge (side 0, first 5 profiles)")
    ax2.set_xlabel("offset along inward normal (px)")
    ax2.set_ylabel("brightness")

    ax3.imshow(noisy.pixels, cmap="gray", vmin=0, vmax=255)
    closed = np.vstack((true_corners, true_corners[:1]))
    ax3.plot(closed[:, 0], closed[:, 1], c="blue", lw=0.6, label="true edges")
    ax3.scatter(points[valid][:, 0], points[valid][:, 1], s=8, c="lime", label="edge points")
    ax3.scatter(
        points[~valid][:, 0], points[~valid][:, 1], s=20, marker="x", c="red", label="invalid"
    )
    ax3.set_xlim(xlim)
    ax3.set_ylim(ylim)
    ax3.set_aspect("equal")
    ax3.legend(loc="lower right", fontsize=8)
    ax3.set_title("measured edge points")
    ax3.set_xlabel("u (px)")
    ax3.set_ylabel("v (px)")
    plt.show()


if __name__ == "__main__":
    main()
