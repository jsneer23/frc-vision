import numpy as np
import pytest
from numpy import float64
from numpy.typing import NDArray

from frc_vision.geometry import TAG_CORNERS_M, C
from frc_vision.homography import dlt, make_H, project_all
from frc_vision.profile import corner_turns, h0_from_corners

# (roll, pitch, yaw) in degrees, t in meters
POSES = [
    ((0, 0, 0), (0.0, 0.0, 1.0)),  # frontal
    ((0, 0, 60), (0.0, 0.0, 1.0)),  # yaw only
    ((0, 50, 0), (0.0, 0.0, 1.0)),  # pitch only
    ((5, 30, 40), (0.0, 0.0, 1.5)),  # both + a little roll
    ((2, 10, -20), (0.3, -0.2, 2.0)),  # off-center
]

TO_CELLS = np.diag([C, C, 1.0])  # (X, Y, 1) in cells -> (X, Y, 1) in meters


def _normalize(H: NDArray[float64]) -> NDArray[float64]:
    return H / H[2, 2]


def _rel_diff(A: NDArray[float64], B: NDArray[float64]) -> float:
    return float(np.abs(A - B).max() / np.abs(B).max())


@pytest.mark.parametrize(("angles", "t"), POSES)
def test_route_a_matches_route_b(angles: tuple[int, int, int], t: tuple[float, ...]) -> None:
    H_true = make_H(*angles, t=np.array(t))
    corners = project_all(H_true, TAG_CORNERS_M)

    # route B: the function under test (DLT in cells)
    H_b = h0_from_corners(corners)

    # route A: DLT in meters, then convert the input side to cells
    H_a = _normalize(dlt(TAG_CORNERS_M, corners) @ TO_CELLS)

    assert _rel_diff(H_a, H_b) < 1e-9


@pytest.mark.parametrize(("angles", "t"), POSES)
def test_matches_truth(angles: tuple[int, int, int], t: tuple[float, ...]) -> None:
    H_true = make_H(*angles, t=np.array(t))
    corners = project_all(H_true, TAG_CORNERS_M)
    H_cells = h0_from_corners(corners)

    assert _rel_diff(H_cells, _normalize(H_true @ TO_CELLS)) < 1e-9

    # an asymmetric interior point: the check that catches corner-order mistakes
    p = np.array([[1.0, -3.0]])
    assert np.abs(project_all(H_cells, p) - project_all(H_true, p * C)).max() < 1e-6

    # the inverse undoes H: pixels -> cells
    H_inv = np.linalg.inv(H_cells)
    assert np.abs(project_all(H_inv, project_all(H_cells, p)) - p).max() < 1e-9


# corner orders, as indices into the clockwise TL, TR, BR, BL list
MIRROR = [0, 3, 2, 1]  # swap TR <-> BL: reflection across the TL-BR diagonal
BOWTIE = [0, 1, 3, 2]  # swap BR <-> BL: the OUTER_CORNER_MASK (lattice) order
CYCLIC = [1, 2, 3, 0]  # start one corner later: a 90° rotation


@pytest.mark.parametrize(("angles", "t"), POSES)
def test_clockwise_corners_have_all_positive_turns(
    angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    corners = project_all(make_H(*angles, t=np.array(t)), TAG_CORNERS_M)
    assert (corner_turns(corners) > 0).all()


@pytest.mark.parametrize(("angles", "t"), POSES)
@pytest.mark.parametrize("order", [MIRROR, BOWTIE], ids=["mirror", "bowtie"])
def test_rejects_wrong_order(
    order: list[int], angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    corners = project_all(make_H(*angles, t=np.array(t)), TAG_CORNERS_M)
    with pytest.raises(ValueError, match="clockwise"):
        h0_from_corners(corners[order])


def test_single_cross_product_misses_bowtie() -> None:
    # why the check needs all four turns: (c1 - c0) x (c3 - c0) only looks at the corner c0,
    # which the bow-tie leaves alone
    c = project_all(make_H(0, 0, 0), TAG_CORNERS_M)

    def single(c: NDArray[float64]) -> float:
        a, b = c[1] - c[0], c[3] - c[0]
        return float(a[0] * b[1] - a[1] * b[0])

    assert single(c) > 0  # correct order
    assert single(c[MIRROR]) < 0  # mirror: caught
    assert single(c[BOWTIE]) > 0  # bow-tie: slips through
    assert not (corner_turns(c[BOWTIE]) > 0).all()  # ...but not past all four turns


def test_cyclic_shift_is_not_detectable() -> None:
    # documents the limit: a shifted start is still a clockwise convex quad, so geometry alone
    # can't tell it's rotated 90°. only the decoded tag orientation can (roadmap step 7).
    c = project_all(make_H(0, 0, 0), TAG_CORNERS_M)
    h0_from_corners(c[CYCLIC])  # no error
