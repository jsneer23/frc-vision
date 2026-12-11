"""
homography related functions including:

    make_H - makes a "true" homography matrix for projecting known position onto camera
    project - projects a point onto the camera given a homography
    project_all - projects a sequence of points onto the camera
    dlt - given 4 tag corner points and corresponding image points, computes an estimated homography
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy import float64

from frc_vision.least_squares import fit_sides, intersect_sides
from frc_vision.profile import edge_profiles, find_edge_points
from frc_vision.tag_geometry import TAG_CORNERS_CELLS

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from frc_vision.render import Patch


def dlt(tag_pts: NDArray[float64], img_pts: NDArray[float64]) -> NDArray[float64]:
    """
    estimates a homography matrix H_hat given an ordered input list of tag_points (which are points
    in tag coordinates) and their similarly ordered matching img_points (points in pixel coordinates
    on the actual camera frame)

    given some vector x_i = (x_i, y_i, 1) which represents the position of a point on the tag in
    tag coordinates, recall that the homography matrix H maps x_i to some point on the camera frame
    given by vector u_i = (u_i, v_i, 1). this gives us the equation H x_i = lambda u_i: equal up to
    a scale factor lambda, where x_i and u_i are vectors, and not the components they represent.

    notice that the 3x3 matrix H we're estimating has 9 unknowns, which can be represented by the
    vector h = [h_11, h_12, h_13, h_21, h_22, h_23, h_31, h_32, h_33]^T.

    given a list of matching vector pairs (x_i, u_i), we can write out a system of equations where
    each entry of H is an unknown and each point pair gives us two equations. namely, given a
    scalar pair (x_i, y_i, u_i, v_i) and some scalar lambda, we can write out the following two
    equations:

        h_11 * x_i + h_12 * y_i + h_13 = lambda * u_i
        h_21 * x_i + h_22 * y_i + h_23 = lambda * v_i
        h_31 * x_i + h_32 * y_i + h_33 = lambda

    substituting lambda from the third equation into the first two gives:

        h_11 * x_i + h_12 * y_i + h_13 - u_i * (h_31 * x_i + h_32 * y_i + h_33) = 0
        h_21 * x_i + h_22 * y_i + h_23 - v_i * (h_31 * x_i + h_32 * y_i + h_33) = 0

    in the typical case we have 4 corner points, which yields 8 equations for 9 unknowns. we can
    write this system as Ah = 0, where A is the matrix of coefficients and h is the 9x1 column
    vector of unknown homography estimates.

    notice then that h is in the null space of A, so it can be computed by finding the last
    right singular vector of A via the SVD.
    """
    rows = []
    for (x, y), (u, v) in zip(tag_pts, img_pts, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    A = np.array(rows)

    H_hat = np.linalg.svd(A).Vh[-1].reshape(3, 3)

    return H_hat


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


def _fit_corner_homography(corners: NDArray[float64]) -> NDArray[float64]:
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


def corner_homography(img: Patch, est_corners: NDArray[float64]) -> NDArray[float64]:

    samples, profiles, _ = edge_profiles(img, est_corners)
    side_points, valid = find_edge_points(samples, profiles)
    side_lines, _, _ = fit_sides(side_points, valid)
    outside_corners = intersect_sides(side_lines)

    return _fit_corner_homography(outside_corners)
