import numpy as np
import pytest
from numpy import float64
from numpy.typing import NDArray

from frc_vision.edge_profiles import edge_profiles, find_edge_points
from frc_vision.geometry import TAG_CORNERS_CELLS, C
from frc_vision.grid_fit import (
    gauss_newton_homography,
    hartley_transform,
    jacobian,
    perpendicular_residuals,
    svd_homography,
)
from frc_vision.homography import make_H, project_all
from frc_vision.least_squares import fit_sides, intersect_sides
from frc_vision.profile import h0_from_corners, image_lines, measure_edge_points
from frc_vision.render import Patch, add_noise, compose_frame, render_tag
from frc_vision.tag import generate_tag
from frc_vision.tag_edges import tag_edges

POSES = [
    ((0, 0, 0), (0.0, 0.0, 1.0)),  # frontal
    ((5, 0, 30), (0.0, 0.0, 1.0)),  # yaw + a little roll
    ((0, 40, 60), (0.0, 0.0, 1.0)),  # pitch + yaw
    ((10, 50, 60), (0.0, 0.0, 1.0)),  # roll + pitch + yaw
    ((2, 10, -20), (0.3, -0.2, 2.0)),  # off-center
    ((0, 0, 0), (0.0, 0.0, 5.0)),  # far
]


def _h_cells(angles: tuple[int, int, int], t: tuple[float, ...]) -> NDArray[float64]:
    H = make_H(*angles, t=np.array(t)) @ np.diag([C, C, 1.0])
    return H / H[2, 2]


def _exact_points(H: NDArray[float64], tag_id: int) -> tuple[NDArray[float64], NDArray[float64]]:
    """points exactly on the true image of every edge, with their tag lines."""
    e = tag_edges(tag_id)
    xy, seg = e.sample(0.25)
    return project_all(H, xy), e.line[seg]


def test_hartley_transform() -> None:
    rng = np.random.default_rng(0)
    pts = rng.normal([700.0, 400.0], [80.0, 30.0], size=(200, 2))
    T = hartley_transform(pts)
    q = (np.column_stack((pts, np.ones(len(pts)))) @ T.T)[:, :2]
    assert np.allclose(q.mean(axis=0), 0.0, atol=1e-9)
    assert np.isclose(np.linalg.norm(q, axis=1).mean(), np.sqrt(2.0))


def test_row_is_kron() -> None:
    # the broadcast in fit_grid_homography builds the same rows as np.kron, and a point on its
    # line gives L . (G p) = 0 for the true G
    H = _h_cells((10, 50, 60), (0.0, 0.0, 1.0))
    points, lines = _exact_points(H, 7)
    p = np.column_stack((points, np.ones(len(points))))
    rows = (lines[:, :, None] * p[:, None, :]).reshape(-1, 9)
    assert np.allclose(rows[5], np.kron(lines[5], p[5]))
    g = np.linalg.inv(H).ravel()
    assert np.abs(rows @ g).max() < 1e-9 * np.abs(rows).max() * np.abs(g).max()


@pytest.mark.parametrize(("angles", "t"), POSES)
@pytest.mark.parametrize("tag_id", [7, 29])
def test_exact_points_give_back_h(
    tag_id: int, angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    H_true = _h_cells(angles, t)
    H = svd_homography(*_exact_points(H_true, tag_id))
    assert np.abs(H - H_true).max() / np.abs(H_true).max() < 1e-9


def test_outer_lines_alone_are_enough() -> None:
    # the 4 outer edges are exactly 2 vertical + 2 horizontal lines: the minimum
    H_true = _h_cells((10, 50, 60), (0.0, 0.0, 1.0))
    points, lines = _exact_points(H_true, 7)
    outer = np.abs(lines[:, 2]) == 4
    H = svd_homography(points[outer], lines[outer])
    assert np.abs(H - H_true).max() / np.abs(H_true).max() < 1e-9


def test_needs_lines_in_both_directions() -> None:
    H_true = _h_cells((0, 0, 0), (0.0, 0.0, 1.0))
    points, lines = _exact_points(H_true, 7)
    vertical = lines[:, 0] != 0
    with pytest.raises(ValueError, match="horizontal"):
        svd_homography(points[vertical], lines[vertical])
    # two horizontal lines but only one vertical one
    one_v = vertical & (lines[:, 2] == 4)
    horizontal = ~vertical
    keep = one_v | horizontal
    with pytest.raises(ValueError, match="1 and"):
        svd_homography(points[keep], lines[keep])


def test_outer_points_match_the_four_line_fit() -> None:
    # with only outer-edge points, 4 lines fix the 8 degrees of freedom exactly, so the joint fit
    # should land very close to fitting each side's line on its own and intersecting them
    # (least_squares.py). not identical: that is a TLS fit per side, this is an algebraic fit.
    rng = np.random.default_rng(2791)
    H_true = _h_cells((5, 0, 30), (0.0, 0.0, 1.0))
    H_m = H_true @ np.diag([1 / C, 1 / C, 1.0])
    frame = add_noise(compose_frame([render_tag(H_m, generate_tag(7))]), sigma=1.0, rng=rng)
    corners_true = project_all(H_true, TAG_CORNERS_CELLS)

    # stage 2: outer edges only, one TLS line per side
    samples, profiles, _ = edge_profiles(frame, corners_true + rng.normal(0, 1, (4, 2)))
    side_points, valid = find_edge_points(samples, profiles)
    side_lines, used, _ = fit_sides(side_points, valid)
    four_line = intersect_sides(side_lines)

    # the same points, through the joint fit: side order top, right, bottom, left
    side_tag_lines = np.array([[0, 1, 4], [1, 0, -4], [0, 1, -4], [1, 0, 4]], float)
    pts = side_points[used]
    lines = np.repeat(side_tag_lines, used.sum(axis=1), axis=0)
    joint = project_all(svd_homography(pts, lines), TAG_CORNERS_CELLS)

    assert np.abs(joint - four_line).max() < 0.02


# poses whose edges are not lined up with the pixel grid (see test_pixel_aligned_edges_are_biased)
NOT_PIXEL_ALIGNED = [
    ((2, 0, 0), (0.0, 0.0, 1.0)),  # frontal with 2 degrees of roll
    ((5, 0, 30), (0.0, 0.0, 1.0)),
    ((0, 40, 60), (0.0, 0.0, 1.0)),
    ((10, 50, 60), (0.0, 0.0, 1.0)),
    ((2, 10, -20), (0.3, -0.2, 2.0)),
    ((3, 0, 0), (0.0, 0.0, 5.0)),  # far
]


def _render(
    H_true: NDArray[float64], rng: np.random.Generator, sigma: float = 1.0
) -> tuple[Patch, NDArray[float64]]:
    """noisy frame of tag 7 and its true outer corners."""
    H_m = H_true @ np.diag([1 / C, 1 / C, 1.0])  # render_tag takes H in meters
    frame = compose_frame([render_tag(H_m, generate_tag(7))])
    if sigma > 0:
        frame = add_noise(frame, sigma=sigma, rng=rng)
    return frame, project_all(H_true, TAG_CORNERS_CELLS)


@pytest.mark.parametrize(("angles", "t"), NOT_PIXEL_ALIGNED)
def test_full_grid_on_rendered_frames(angles: tuple[int, int, int], t: tuple[float, ...]) -> None:
    # end to end: noisy render, H0 from slightly wrong corners, edge points, joint fit
    rng = np.random.default_rng(7)
    H_true = _h_cells(angles, t)
    frame, corners_true = _render(H_true, rng)
    H0 = h0_from_corners(corners_true + rng.normal(0.0, 0.1, (4, 2)))

    ep = measure_edge_points(frame, tag_edges(7), H0)
    H = svd_homography(ep.points, ep.lines)
    err = np.linalg.norm(project_all(H, TAG_CORNERS_CELLS) - corners_true, axis=1)
    assert err.max() < 0.05


def test_pixel_aligned_edges_are_biased() -> None:
    # documents a limit of the edge measurement, not of the fit. on a frontal tag with no roll,
    # every point on an edge sits at the same sub-pixel position, so they all share the same
    # pixel-locking bias and fitting many points cannot average it out. a little roll varies the
    # position along each edge and the bias cancels.
    rng = np.random.default_rng(0)
    errors = []
    for angles in ((0, 0, 0), (2, 0, 0)):
        H_true = _h_cells(angles, (0.0, 0.0, 1.0))
        frame, corners_true = _render(H_true, rng, sigma=0.0)  # no noise at all
        ep = measure_edge_points(frame, tag_edges(7), H_true)
        H = svd_homography(ep.points, ep.lines)
        errors.append(np.linalg.norm(project_all(H, TAG_CORNERS_CELLS) - corners_true, axis=1))
    aligned, rolled = errors
    assert aligned.max() > 0.08  # noise-free and still about 0.1 px off
    assert rolled.max() < 0.03


# ---------------------------------------------------------------------------
# Gauss-Newton
# ---------------------------------------------------------------------------


def _noisy_edge_points(
    angles: tuple[int, int, int], t: tuple[float, ...], seed: int = 3
) -> tuple[NDArray[float64], NDArray[float64], NDArray[float64]]:
    """measured edge points on a noisy render, their tag lines, and the true H."""
    rng = np.random.default_rng(seed)
    H_true = _h_cells(angles, t)
    frame, corners_true = _render(H_true, rng)
    H0 = h0_from_corners(corners_true + rng.normal(0.0, 0.1, (4, 2)))
    ep = measure_edge_points(frame, tag_edges(7), H0)
    return ep.points, ep.lines, H_true


def test_residuals_are_pixel_distances() -> None:
    # same numbers as the normalized image lines from profile.image_lines
    points, lines, H_true = _noisy_edge_points((10, 50, 60), (0.0, 0.0, 1.0))
    p = np.column_stack((points, np.ones(len(points))))
    d = perpendicular_residuals(np.linalg.inv(H_true), p, lines)
    img = image_lines(H_true, lines)
    expected = np.einsum("ij,ij->i", img[:, :2], points) + img[:, 2]
    assert np.allclose(d, expected)


def test_residuals_ignore_the_scale_of_g() -> None:
    points, lines, H_true = _noisy_edge_points((0, 40, 60), (0.0, 0.0, 1.0))
    p = np.column_stack((points, np.ones(len(points))))
    G = np.linalg.inv(H_true)
    assert np.allclose(
        perpendicular_residuals(G, p, lines), perpendicular_residuals(7.5 * G, p, lines)
    )


def test_jacobian_matches_finite_differences() -> None:
    # nudge each entry of G by +-eps and compare the change in d with the analytic Jacobian.
    # done in normalized coordinates (as refine_grid_homography does) at a slightly wrong G
    points, lines, H_true = _noisy_edge_points((10, 50, 60), (0.0, 0.0, 1.0))
    T = hartley_transform(points)
    p = np.column_stack((points, np.ones(len(points)))) @ T.T
    rng = np.random.default_rng(1)
    G = np.linalg.inv(H_true) @ np.linalg.inv(T)
    G = G / G[2, 2] + rng.normal(0.0, 1e-3, (3, 3))  # type: ignore

    J = jacobian(G, p, lines)
    eps = 1e-6
    J_fd = np.empty_like(J)
    for idx in range(9):
        dG = np.zeros(9)
        dG[idx] = eps
        dG = dG.reshape(3, 3)
        plus = perpendicular_residuals(G + dG, p, lines)
        minus = perpendicular_residuals(G - dG, p, lines)
        J_fd[:, idx] = (plus - minus) / (2 * eps)
    assert np.abs(J - J_fd).max() < 1e-6 * np.abs(J).max()


@pytest.mark.parametrize(("angles", "t"), POSES)
def test_converges_to_truth_from_a_wrong_start(
    angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    # exact points, but start from an H whose corners are each ~2 px off
    rng = np.random.default_rng(5)
    H_true = _h_cells(angles, t)
    points, lines = _exact_points(H_true, 7)
    corners = project_all(H_true, TAG_CORNERS_CELLS) + rng.normal(0.0, 2.0, (4, 2))
    H, report = gauss_newton_homography(points, lines, H_init=h0_from_corners(corners))
    assert report.converged
    assert report.rms_px[0] > 0.1  # it really did start wrong
    assert report.rms_px[-1] < 1e-8
    assert np.abs(H - H_true).max() / np.abs(H_true).max() < 1e-8


@pytest.mark.parametrize(("angles", "t"), NOT_PIXEL_ALIGNED)
def test_refinement_lowers_the_pixel_rms(
    angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    # Gauss-Newton minimizes the RMS pixel distance, so it can only match or beat the linear fit
    # on that measure, and from the linear start it should converge in a few steps
    points, lines, _ = _noisy_edge_points(angles, t)
    H_lin = svd_homography(points, lines)
    p = np.column_stack((points, np.ones(len(points))))
    rms_lin = float(np.sqrt(np.mean(perpendicular_residuals(np.linalg.inv(H_lin), p, lines) ** 2)))

    _, report = gauss_newton_homography(points, lines)
    assert report.converged
    assert report.iterations <= 6
    assert np.isclose(report.rms_px[0], rms_lin)
    assert report.rms_px[-1] <= rms_lin + 1e-12
    assert all(b <= a + 1e-12 for a, b in zip(report.rms_px, report.rms_px[1:], strict=False))


def test_equal_weights_on_a_frontal_tag() -> None:
    # frontal: every line already has the same weight in the linear fit, so Gauss-Newton barely
    # moves it
    points, lines, _ = _noisy_edge_points((2, 0, 0), (0.0, 0.0, 1.0))
    H_lin = svd_homography(points, lines)
    H, _ = gauss_newton_homography(points, lines)
    moved = np.linalg.norm(
        project_all(H, TAG_CORNERS_CELLS) - project_all(H_lin, TAG_CORNERS_CELLS), axis=1
    )
    assert moved.max() < 0.005
