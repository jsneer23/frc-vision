from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy import bool_, float64
from numpy.typing import NDArray

from frc_vision.tag import generate_tag


@dataclass(frozen=True)
class TagEdges:
    xy: NDArray[float64]  # (N, 2) sample position on the tag
    line: NDArray[
        float64
    ]  # (N, 3) homogeneous tag line it lies on: (1, 0, -k) for X = k, (0, 1, -k) for Y = k
    vertical: NDArray[bool_]  # (N,) True: on a line X = k; False: on Y = k
    white_positive: NDArray[
        bool_
    ]  # (N,) white on the +X (vertical) or +Y (horizontal) side of the edge
    junction_lo: NDArray[
        float64
    ]  # (N,) along-position (integer, cells) of the nearest junction below the sample
    junction_hi: NDArray[
        float64
    ]  # (N,) along-position (integer, cells) of the nearest junction above the sample

    @property
    def along(self) -> NDArray[float64]:
        """(N,) position along the line: Y for vertical lines (X = k), X for horizontal (Y = k)."""
        return np.where(self.vertical, self.xy[:, 1], self.xy[:, 0])

    @property
    def junction_dist(self) -> NDArray[float64]:
        """(N,) distance along the line to the nearest junction, in cells."""
        a = self.along
        return np.minimum(a - self.junction_lo, self.junction_hi - a)


def _vertical_edges(
    cells: NDArray[bool_], spacing: float
) -> tuple[NDArray[float64], NDArray[float64], NDArray[bool_], NDArray[float64], NDArray[float64]]:
    """
    finds vertical edges in a padded 10x10 cell grid (True = white) and samples along Y axis

    notice that you can find horizontal edges by calling this function on the grid transpose
    """

    # create sample points along each line in the tag lattice
    # notice the indicees are in (1, 2, ..., 8) because idx 0 and 9 are padded border.
    # samples sit at half-spacing offsets, so none lands exactly on a lattice point
    along = np.arange(-4 + spacing / 2, 4, spacing)  # sample positions along each line, in cells
    rows = np.floor(along + 5).astype(int)  # row indicies of each sample position (1, 2, ..., 8)
    lattice = np.arange(-4, 5)  # [-4, -3, ..., 3, 4]
    row_idx = lattice + 5  # row indicies of each lattice point (1, 2, ..., 9)

    ks, alongs, white_pos, j_lo, j_hi = [], [], [], [], []
    for m in range(1, 10):
        # for each vertical line, find the left and right cells
        left, right = cells[:, m - 1], cells[:, m]

        # left[rows] is the left cell value at each sample position
        # so is_edge is the edge information for each sample
        is_edge = left[rows] != right[rows]
        if not is_edge.any():
            continue

        # compute which lattice points are not also corners (i.e. the left cells above and below and
        # the right cells above and below are all the same). remaining lattice points are corners,
        # which are junctions where edges meet or end. the black border always makes -4 and +4
        # junctions (padding row is white, border row is black), so every sample has a junction
        # on both sides.
        free = (left[row_idx - 1] == left[row_idx]) & (right[row_idx - 1] == right[row_idx])
        junctions = lattice[~free].astype(float64)

        a = along[is_edge]  # sample positions on each line where an edge was found
        ks.append(np.full(a.size, m - 5))
        alongs.append(a)
        white_pos.append(right[rows[is_edge]])  # +X side is the right-hand cell

        # nearest junction below and above each sample: (samples, junctions) comparison grid,
        # mask out junctions on the wrong side with -inf / +inf, then take the max / min
        below = junctions[None, :] <= a[:, None]
        j_lo.append(np.where(below, junctions[None, :], -np.inf).max(axis=1))
        j_hi.append(np.where(~below, junctions[None, :], np.inf).min(axis=1))

    return (
        np.concatenate(ks),
        np.concatenate(alongs),
        np.concatenate(white_pos),
        np.concatenate(j_lo),
        np.concatenate(j_hi),
    )


def tag_edges_from_cells(cells: NDArray[bool_], spacing: float = 0.05) -> TagEdges:
    """returns edge samples for a padded 10x10 cell grid (True = white)."""
    kv, av, wv, lov, hiv = _vertical_edges(cells, spacing)  # lines X = k, sampled along Y
    kh, ah, wh, loh, hih = _vertical_edges(cells.T, spacing)  # lines Y = k, sampled along X

    xy = np.concatenate((np.column_stack((kv, av)), np.column_stack((ah, kh)))).astype(float64)
    ones, zeros = np.ones(kv.size), np.zeros(kv.size)
    line_v = np.column_stack((ones, zeros, -kv))
    line_h = np.column_stack((np.zeros(kh.size), np.ones(kh.size), -kh))

    edges = TagEdges(
        xy=xy,
        line=np.concatenate((line_v, line_h)).astype(float64),
        vertical=np.concatenate((np.ones(kv.size, bool), np.zeros(kh.size, bool))),
        white_positive=np.concatenate((wv, wh)),
        junction_lo=np.concatenate((lov, loh)),
        junction_hi=np.concatenate((hiv, hih)),
    )
    for arr in (
        edges.xy,
        edges.line,
        edges.vertical,
        edges.white_positive,
        edges.junction_lo,
        edges.junction_hi,
    ):
        arr.flags.writeable = False  # cached and shared between callers
    return edges


@cache
def tag_edges(tag_id: int, spacing: float = 0.05) -> TagEdges:
    """Edge samples for one tag ID, computed once and cached."""
    return tag_edges_from_cells(generate_tag(tag_id), spacing)


def plot_tag_edges(tag_id: int, min_junction_dist: float = 0.2) -> None:
    import matplotlib.pyplot as plt

    e = tag_edges(tag_id)
    keep = e.junction_dist >= min_junction_dist
    plt.imshow(generate_tag(tag_id), cmap="gray", interpolation="nearest", extent=(-5, 5, 5, -5))
    for vert, wp, color, label in [
        (True, True, "tab:red", "X = k, white on +X"),
        (True, False, "tab:orange", "X = k, white on -X"),
        (False, True, "tab:blue", "Y = k, white on +Y"),
        (False, False, "tab:cyan", "Y = k, white on -Y"),
    ]:
        m = keep & (e.vertical == vert) & (e.white_positive == wp)
        plt.scatter(e.xy[m, 0], e.xy[m, 1], s=2, c=color, label=label)
    plt.gca().set_aspect("equal")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    plt.title(f"tag {tag_id}: edge samples (>= {min_junction_dist} cells from junctions)")
    plt.xlabel("X (cells)")
    plt.ylabel("Y (cells)")
    plt.show()


if __name__ == "__main__":
    plot_tag_edges(7)
