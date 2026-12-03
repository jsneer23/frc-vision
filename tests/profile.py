import numpy as np
import pytest
from numpy import float64
from numpy.typing import NDArray

from frc_vision.geometry import C
from frc_vision.homography import make_H, project_all
from frc_vision.profile import ProfileGeometry, image_lines, profile_geometry
from frc_vision.tag import generate_tag
from frc_vision.tag_edges import TagEdges, tag_edges

# (roll, pitch, yaw) in degrees, t in metres. includes the strongly skewed poses, where image
# right angles are off by up to ~56°
POSES = [
    ((0, 0, 0), (0.0, 0.0, 1.0)),  # frontal
    ((0, 0, 60), (0.0, 0.0, 1.0)),  # yaw only
    ((0, 50, 0), (0.0, 0.0, 1.0)),  # pitch only
    ((0, 40, 60), (0.0, 0.0, 1.0)),  # pitch + yaw, ~42° skew
    ((10, 50, 60), (0.0, 0.0, 1.0)),  # roll + pitch + yaw, ~56° skew
    ((2, 10, -20), (0.3, -0.2, 2.0)),  # off-center
    ((0, 0, 0), (0.0, 0.0, 5.0)),  # far: ~4 px cells
]
TAG_IDS = [7, 29]


def _h_cells(angles: tuple[int, int, int], t: tuple[float, ...]) -> NDArray[float64]:
    H = make_H(*angles, t=np.array(t)) @ np.diag([C, C, 1.0])
    return H / H[2, 2]


def _signed_dist(lines: NDArray[float64], uv: NDArray[float64]) -> NDArray[float64]:
    return np.einsum("ij,ij->i", lines[:, :2], uv) + lines[:, 2]


def _setup(
    tag_id: int, angles: tuple[int, int, int], t: tuple[float, ...]
) -> tuple[TagEdges, NDArray[float64], ProfileGeometry]:
    e = tag_edges(tag_id)
    H = _h_cells(angles, t)
    return e, H, profile_geometry(e, H)


def _along(e: TagEdges, seg: NDArray[np.intp], xy: NDArray[float64]) -> NDArray[float64]:
    return np.where(e.vertical[seg], xy[:, 1], xy[:, 0])


@pytest.mark.parametrize(("angles", "t"), POSES)
@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_centers_lie_on_their_segments(
    tag_id: int, angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    e, H, g = _setup(tag_id, angles, t)
    assert np.abs(_signed_dist(g.lines, g.centers)).max() < 1e-6  # on the image line

    # mapped back to the tag: on the segment's tag line, strictly between its corners
    xy = project_all(np.linalg.inv(H), g.centers)
    on_line = np.einsum("ij,ij->i", e.line[g.seg], np.column_stack((xy, np.ones(len(xy)))))
    assert np.abs(on_line).max() < 1e-9
    along = _along(e, g.seg, xy)
    assert (along > e.corner_lo[g.seg]).all()
    assert (along < e.corner_hi[g.seg]).all()


@pytest.mark.parametrize(("angles", "t"), POSES)
@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_spacing_is_about_one_pixel(
    tag_id: int, angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    e, H, g = _setup(tag_id, angles, t)
    length = np.linalg.norm(project_all(H, e.end) - project_all(H, e.start), axis=1)
    count = np.bincount(g.seg, minlength=len(e.line))
    assert np.array_equal(count, np.floor(length))  # floor(L / 1 px) profiles per segment

    # neighbouring profiles on a segment: gap = L / n, which is between 1 and 2 px
    same = g.seg[1:] == g.seg[:-1]
    gap = np.linalg.norm(np.diff(g.centers, axis=0), axis=1)[same]
    assert (gap >= 1.0 - 1e-9).all()
    assert np.allclose(gap, (length / np.maximum(count, 1))[g.seg[1:][same]])


@pytest.mark.parametrize(("angles", "t"), POSES)
@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_dirs_are_unit_and_perpendicular_to_the_projected_edge(
    tag_id: int, angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    e, H, g = _setup(tag_id, angles, t)
    assert np.allclose(np.linalg.norm(g.dirs, axis=1), 1.0)
    edge_dir = project_all(H, e.end) - project_all(H, e.start)
    edge_dir /= np.linalg.norm(edge_dir, axis=1, keepdims=True)
    assert np.abs(np.einsum("ij,ij->i", edge_dir[g.seg], g.dirs)).max() < 1e-9


@pytest.mark.parametrize(("angles", "t"), POSES)
@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_dirs_point_white_to_black(
    tag_id: int, angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    # independent of white_positive: step a little each way along dirs, map back to the tag with
    # H^-1, and look the color up in the cell grid. True = white.
    e, H, g = _setup(tag_id, angles, t)
    cells = generate_tag(tag_id)

    # near a corner a step across the edge can change cells: skip the last 0.2 cell
    along = _along(e, g.seg, project_all(np.linalg.inv(H), g.centers))
    away = (along - e.corner_lo[g.seg] > 0.2) & (e.corner_hi[g.seg] - along > 0.2)
    assert away.sum() > 50

    def color(uv: NDArray[float64]) -> NDArray[np.bool_]:
        xy = project_all(np.linalg.inv(H), uv)
        col, row = np.floor(xy[:, 0] + 5).astype(int), np.floor(xy[:, 1] + 5).astype(int)
        return cells[row, col]

    step = 0.3  # px: small enough to stay inside one cell on ~4 px cells
    before = color(g.centers[away] - step * g.dirs[away])
    after = color(g.centers[away] + step * g.dirs[away])
    assert before.all()  # white before the edge
    assert not after.any()  # black after it


@pytest.mark.parametrize("scale", [-3.0, 0.01, 250.0])
def test_result_does_not_depend_on_the_scale_or_sign_of_h(scale: float) -> None:
    e = tag_edges(7)
    H = _h_cells((10, 50, 60), (0.0, 0.0, 1.0))
    a = profile_geometry(e, H)
    b = profile_geometry(e, scale * H)
    assert np.array_equal(a.seg, b.seg)
    assert np.allclose(a.centers, b.centers)
    assert np.allclose(a.dirs, b.dirs)
    assert np.allclose(a.lines, b.lines)  # normalising by H[2, 2] fixes the sign too


def test_spacing_parameter() -> None:
    # doubling the spacing roughly halves the number of profiles
    e = tag_edges(7)
    H = _h_cells((0, 0, 0), (0.0, 0.0, 1.0))
    n1 = len(profile_geometry(e, H, spacing_px=1.0).seg)
    n2 = len(profile_geometry(e, H, spacing_px=2.0).seg)
    assert abs(n1 / n2 - 2.0) < 0.1


def test_image_lines_frontal() -> None:
    # frontal at 1 m: H_cells = K diag(C, C, 1), so X = k lands on the vertical image line
    # u = cx + f*C*k, i.e. normalised line (1, 0, -(cx + f*C*k)) up to sign
    H = _h_cells((0, 0, 0), (0.0, 0.0, 1.0))
    L = np.array([[1.0, 0.0, -2.0]])  # X = 2
    line = image_lines(H, L)[0]
    line = line * np.sign(line[0])
    expected_u = H[0, 2] + H[0, 0] * 2
    assert np.allclose(line, [1.0, 0.0, -expected_u])
