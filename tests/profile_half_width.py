import numpy as np
import pytest
from numpy import float64
from numpy.typing import NDArray

from frc_vision.geometry import C
from frc_vision.homography import make_H, project_all
from frc_vision.profile import (
    ProfileGeometry,
    choose_half_width,
    image_lines,
    max_half_width,
    min_cell_px,
    profile_geometry,
)
from frc_vision.tag_edges import TagEdges, tag_edges

SKEWED = [
    ((0, 40, 60), (0.0, 0.0, 1.0)),
    ((10, 50, 60), (0.0, 0.0, 1.0)),
    ((2, 10, -20), (0.3, -0.2, 2.0)),
]


def _h_cells(angles: tuple[int, int, int], t: tuple[float, ...]) -> NDArray[float64]:
    H = make_H(*angles, t=np.array(t)) @ np.diag([C, C, 1.0])
    return H / H[2, 2]


def _half_width(
    e: TagEdges, angles: tuple[int, int, int], t: tuple[float, ...]
) -> tuple[NDArray[float64], NDArray[np.intp], ProfileGeometry, NDArray[float64]]:
    """max_hw, limited_by, the profile geometry and the H they came from."""
    H = _h_cells(angles, t)
    g = profile_geometry(e, H)
    max_hw, limited_by = max_half_width(e, g, H)
    return max_hw, limited_by, g, H


def _corner_dist_cells(e: TagEdges, g: ProfileGeometry, H: NDArray[float64]) -> NDArray[float64]:
    """distance (cells) from each profile center to the nearer corner of its segment."""
    xy = project_all(np.linalg.inv(H), g.centers)  # back to the tag
    along = np.where(e.vertical[g.seg], xy[:, 1], xy[:, 0])
    return np.minimum(along - e.corner_lo[g.seg], e.corner_hi[g.seg] - along)


@pytest.mark.parametrize("depth", [1.0, 4.0])
def test_frontal_max_hw_is_one_cell_minus_clearance(depth: float) -> None:
    # frontal: no skew, so crossing lines run parallel to the profiles and never limit them
    # (except right at a corner). the limit is the parallel neighbor one cell away:
    # f*C/depth px, minus 1 px clearance
    e = tag_edges(7)
    max_hw, limited_by, g, H = _half_width(e, (0, 0, 0), (0.0, 0.0, depth))

    clear = _corner_dist_cells(e, g, H) * H[0, 0] >= 1.0  # more than 1 px from a corner
    vertical = e.vertical[g.seg]
    v, h = clear & vertical, clear & ~vertical
    assert v.any()
    assert h.any()
    assert np.allclose(max_hw[v], H[0, 0] - 1.0)  # vertical edges: px per cell across = H[0, 0]
    assert np.allclose(max_hw[h], H[1, 1] - 1.0)
    assert (limited_by[clear] >= 2).all()  # limited by a parallel neighbor


def test_frontal_profiles_at_a_corner_are_unusable() -> None:
    # within 1 px of a corner the crossing line is closer than the clearance along the whole
    # profile, even though the profile runs parallel to it
    e = tag_edges(7)
    max_hw, _, g, H = _half_width(e, (0, 0, 0), (0.0, 0.0, 1.0))
    too_close = _corner_dist_cells(e, g, H) * min(H[0, 0], H[1, 1]) < 0.99
    assert too_close.any()
    assert (max_hw[too_close] < 0).all()


@pytest.mark.parametrize(("angles", "t"), SKEWED)
def test_max_hw_is_exactly_the_limit(angles: tuple[int, int, int], t: tuple[float, ...]) -> None:
    # brute force: just under max_hw both ends clear every candidate line; just over, one doesn't
    e = tag_edges(7)
    max_hw, _, g, H = _half_width(e, angles, t)

    # rebuild the four candidate tag lines per profile, straight from the definitions
    lines = []
    for s in g.seg:
        k, lo, hi = e.k[s], e.corner_lo[s], e.corner_hi[s]
        if e.vertical[s]:  # on X = k: crossing lines Y = lo, Y = hi; neighbors X = k +- 1
            lines.append([(0, 1, -lo), (0, 1, -hi), (1, 0, -(k - 1)), (1, 0, -(k + 1))])
        else:  # on Y = k: crossing lines X = lo, X = hi; neighbors Y = k +- 1
            lines.append([(1, 0, -lo), (1, 0, -hi), (0, 1, -(k - 1)), (0, 1, -(k + 1))])
    n = len(g.seg)
    img = image_lines(H, np.array(lines, float).reshape(-1, 3)).reshape(n, 4, 3)

    def min_end_clearance(hw: NDArray[float64]) -> NDArray[float64]:
        worst = np.full(n, np.inf)
        for s in (-1.0, 1.0):
            end = g.centers + s * hw[:, None] * g.dirs
            d = np.abs(np.einsum("nkj,nj->nk", img[:, :, :2], end) + img[:, :, 2])
            worst = np.minimum(worst, d.min(axis=1))
        return worst

    usable = (max_hw > 0.1) & np.isfinite(max_hw)
    assert usable.sum() > 100
    hw = np.where(usable, max_hw, 0.0)
    under = min_end_clearance(hw - 1e-6)[usable]
    over = min_end_clearance(hw + 1e-3)[usable]
    assert (under >= 1.0 - 1e-6).all()
    assert (over < 1.0).all()


def test_skew_brings_in_corner_limits() -> None:
    # frontal: corners only limit profiles right next to them. strongly skewed: the slanted
    # crossing lines cut into many more profiles
    e = tag_edges(7)
    _, limited_by_frontal, _, _ = _half_width(e, (0, 0, 0), (0.0, 0.0, 1.0))
    _, limited_by_skewed, _, _ = _half_width(e, (10, 50, 60), (0.0, 0.0, 1.0))
    by_corner_frontal = (limited_by_frontal < 2).mean()
    by_corner_skewed = (limited_by_skewed < 2).mean()
    assert by_corner_skewed > 2 * by_corner_frontal


def test_max_hw_does_not_depend_on_the_scale_or_sign_of_h() -> None:
    # only |distance| and |d . m| are used, so any non-zero multiple of H gives the same limits
    e = tag_edges(7)
    H = _h_cells((10, 50, 60), (0.0, 0.0, 1.0))
    g = profile_geometry(e, H)
    a, a_by = max_half_width(e, g, H)
    b, b_by = max_half_width(e, g, -3.0 * H)
    assert np.allclose(a, b)
    assert np.array_equal(a_by, b_by)


@pytest.mark.parametrize("depth", [1.0, 3.0, 5.0])
def test_min_cell_px_frontal(depth: float) -> None:
    # frontal: every cell is f*C/depth px, with fx and fy slightly different
    H = _h_cells((0, 0, 0), (0.0, 0.0, depth))
    assert np.isclose(min_cell_px(H), min(H[0, 0], H[1, 1]))


def test_min_cell_px_sees_foreshortening() -> None:
    # yaw squashes X: the shortest side is much shorter than the frontal cell at the same depth
    frontal = min_cell_px(_h_cells((0, 0, 0), (0.0, 0.0, 1.0)))
    yawed = min_cell_px(_h_cells((0, 0, 60), (0.0, 0.0, 1.0)))
    assert yawed < 0.6 * frontal


@pytest.mark.parametrize(
    ("angles", "t", "expected"),
    [
        ((0, 0, 0), (0.0, 0.0, 1.0), 3.0),
        ((0, 0, 0), (0.0, 0.0, 5.0), 2.0),
        ((10, 50, 60), (0.0, 0.0, 1.0), 3.0),
        ((10, 50, 60), (0.0, 0.0, 3.0), 2.0),
    ],
)
def test_choose_half_width(
    angles: tuple[int, int, int], t: tuple[float, ...], expected: float
) -> None:
    assert choose_half_width(_h_cells(angles, t)) == expected
