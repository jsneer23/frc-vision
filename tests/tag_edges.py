import numpy as np
import pytest
from numpy import bool_
from numpy.typing import NDArray

from frc_vision.tag import generate_tag, tag_corner_matrix
from frc_vision.tag_edges import tag_edges, tag_edges_from_cells

TAG_IDS = [0, 7, 29, 586]


def _black_square() -> NDArray[bool_]:
    cells = np.ones((10, 10), dtype=bool)
    cells[1:9, 1:9] = False
    return cells


@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_segments_are_between_lattice_points(tag_id: int) -> None:
    e = tag_edges(tag_id)
    assert (e.corner_lo < e.corner_hi).all()
    for j in (e.corner_lo, e.corner_hi):
        assert (j == np.round(j)).all()
        assert ((j >= -4) & (j <= 4)).all()


@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_matches_brute_force(tag_id: int) -> None:
    # independent of the segment logic: walk every unit cell boundary of the tag, decide from the
    # cells alone whether it is an edge and which side is white, then check the segments cover
    # exactly those boundaries with the right white side
    cells = generate_tag(tag_id)
    expected = set()
    for k in range(-4, 5):
        for j in range(-4, 4):  # the unit boundary from along = j to j + 1
            r, c = j + 5, k + 5
            # vertical line X = k: cells left (column c - 1) and right (column c) of it, row r
            if cells[r, c - 1] != cells[r, c]:
                expected.add((True, k, j, bool(cells[r, c])))
            # horizontal line Y = k: cells above (row c - 1) and below (row c) of it, column r
            if cells[c - 1, r] != cells[c, r]:
                expected.add((False, k, j, bool(cells[c, r])))

    e = tag_edges(tag_id)
    covered = set()
    for s in range(len(e.line)):
        for j in range(int(e.corner_lo[s]), int(e.corner_hi[s])):
            unit = (bool(e.vertical[s]), int(e.k[s]), j, bool(e.white_positive[s]))
            assert unit not in covered  # no overlapping segments
            covered.add(unit)
    assert covered == expected


@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_segments_end_where_something_changes(tag_id: int) -> None:
    # interior points of a segment are free lattice points: the cells on each side are the same
    # just before and just after them. (that is what makes a segment one straight, single-colour
    # piece of edge.)
    cells = generate_tag(tag_id)
    e = tag_edges(tag_id)
    for s in range(len(e.line)):
        k = int(e.k[s])
        for j in range(int(e.corner_lo[s]) + 1, int(e.corner_hi[s])):
            if e.vertical[s]:
                before = (cells[j + 4, k + 4], cells[j + 4, k + 5])
                after = (cells[j + 5, k + 4], cells[j + 5, k + 5])
            else:
                before = (cells[k + 4, j + 4], cells[k + 5, j + 4])
                after = (cells[k + 4, j + 5], cells[k + 5, j + 5])
            assert before == after


@pytest.mark.parametrize("tag_id", TAG_IDS)
def test_segment_ends_are_the_tag_corners(tag_id: int) -> None:
    # every segment starts and ends at an L-, X- or outer corner, and every corner ends a segment
    e = tag_edges(tag_id)
    ends = np.concatenate((e.start, e.end)).round().astype(int)
    rows, cols = np.nonzero(tag_corner_matrix(tag_id))  # 9x9 grid: row = Y + 4, col = X + 4
    corners = {(int(c) - 4, int(r) - 4) for r, c in zip(rows, cols, strict=True)}
    assert {(int(x), int(y)) for x, y in ends} == corners


def test_plain_black_square() -> None:
    # no data bits: just the four sides of the border, each running from corner to corner
    e = tag_edges_from_cells(_black_square())
    assert len(e.line) == 4
    assert (e.corner_lo == -4).all()
    assert (e.corner_hi == 4).all()


def test_single_white_cell() -> None:
    # one white cell at row 4, col 4 spans X in [-1, 0], Y in [-1, 0]: four short sides from -1
    # to 0, plus the four border sides
    cells = _black_square()
    cells[4, 4] = True
    e = tag_edges_from_cells(cells)
    inner = np.isin(e.k, [-1, 0])
    assert inner.sum() == 4
    assert (e.corner_lo[inner] == -1).all()
    assert (e.corner_hi[inner] == 0).all()
    assert len(e.line) == 8


def test_x_corner_splits_the_edge() -> None:
    # two white cells touching at a corner (rows 4, 5 / cols 4, 5): the line X = 0 is an edge on
    # both sides of Y = 0, but the white side swaps there, so it is two segments
    cells = _black_square()
    cells[4, 4] = True  # X in [-1, 0], Y in [-1, 0]
    cells[5, 5] = True  # X in [0, 1], Y in [0, 1]
    e = tag_edges_from_cells(cells)
    on_x0 = e.vertical & (e.k == 0)
    assert on_x0.sum() == 2
    order = np.argsort(e.corner_lo[on_x0])
    lo, hi = e.corner_lo[on_x0][order], e.corner_hi[on_x0][order]
    white = e.white_positive[on_x0][order]
    assert lo.tolist() == [-1, 0]
    assert hi.tolist() == [0, 1]
    assert white.tolist() == [False, True]  # white on -X above Y = 0, on +X below it


def test_sample_spacing() -> None:
    e = tag_edges(7)
    xy, seg = e.sample(0.05)
    assert len(xy) == len(seg)
    # each segment of length n cells gets n / 0.05 points, all on its line
    lengths = e.corner_hi - e.corner_lo
    assert np.array_equal(np.bincount(seg, minlength=len(e.line)), np.round(lengths / 0.05))
    on_line = np.einsum("ij,ij->i", e.line[seg], np.column_stack((xy, np.ones(len(xy)))))
    assert np.allclose(on_line, 0.0)
