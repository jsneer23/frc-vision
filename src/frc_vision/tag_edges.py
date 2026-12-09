"""
computes all edges in a tag for use in the inside edges homography fit
"""

from dataclasses import dataclass
from functools import cache
from itertools import pairwise

import numpy as np
from numpy import bool_, float64
from numpy.typing import NDArray

from frc_vision.tag import generate_tag


@dataclass(frozen=True)
class TagEdges:
    """
    every visible edge in a tag, as straight segments that run from one corner to the next.
    """

    line: NDArray[
        float64
    ]  # (S, 3) homogeneous tag line: (1, 0, -k) for X = k, (0, 1, -k) for Y = k
    vertical: NDArray[bool_]  # (S,) True: on a line X = k; False: on Y = k
    corner_lo: NDArray[float64]  # (S,) along-position of the corner where the segment starts
    corner_hi: NDArray[float64]  # (S,) along-position of the corner where it ends
    white_positive: NDArray[
        bool_
    ]  # (S,) white on the +X (vertical) or +Y (horizontal) side of the edge

    @property
    def k(self) -> NDArray[float64]:
        """(S,) the fixed coordinate of each segment's line (X = k or Y = k)."""
        return -self.line[:, 2]

    def point(self, along: NDArray[float64]) -> NDArray[float64]:
        """(S, 2) tag point on each segment's line at the given along-position (one per segment)."""
        return np.where(
            self.vertical[:, None],
            np.column_stack((self.k, along)),
            np.column_stack((along, self.k)),
        )

    @property
    def start(self) -> NDArray[float64]:
        """(S, 2) start point of each segment (at corner_lo)."""
        return self.point(self.corner_lo)

    @property
    def end(self) -> NDArray[float64]:
        """(S, 2) end point of each segment (at corner_hi)."""
        return self.point(self.corner_hi)

    def sample(self, spacing: float = 0.05) -> tuple[NDArray[float64], NDArray[np.intp]]:
        """
        evenly spaced points along every segment, in cells, for plotting and checks.

        points sit at corner_lo + spacing/2, + 3 spacing/2, ... up to corner_hi, so none lands
        on a lattice point. returns (xy (N, 2), seg (N,)): seg[i] is the segment point i is on.
        """
        xy, seg = [], []
        for s in range(len(self.line)):
            along = np.arange(self.corner_lo[s] + spacing / 2, self.corner_hi[s], spacing)
            fixed = np.full(along.size, self.k[s])
            pts = (fixed, along) if self.vertical[s] else (along, fixed)
            xy.append(np.column_stack(pts))
            seg.append(np.full(along.size, s))
        return np.concatenate(xy), np.concatenate(seg).astype(np.intp)


def _vertical_segments(
    cells: NDArray[bool_],
) -> tuple[NDArray[float64], NDArray[float64], NDArray[float64], NDArray[bool_]]:
    """
    edge segments on the vertical lines X = k of a padded 10x10 cell grid (True = white).

    call it on the grid transpose to get the horizontal lines Y = k.
    returns (k, corner_lo, corner_hi, white_positive), one entry per segment.
    """
    lattice = np.arange(-4, 5)  # [-4, -3, ..., 3, 4]
    row_idx = lattice + 5  # row indices of the cells just below each lattice point (1, ..., 9)

    ks, los, his, white = [], [], [], []
    for m in range(1, 10):
        # the vertical line X = m - 5 runs between cell columns m - 1 (left) and m (right)
        left, right = cells[:, m - 1], cells[:, m]

        # a lattice point is free when the cells above and below it match on both sides: the
        # edge (or the lack of one) just carries on. every other lattice point is a break,
        # where something changes along this line. -4 and +4 are always breaks (white padding
        # row vs black border), so the breaks split the whole line into pieces.
        free = (left[row_idx - 1] == left[row_idx]) & (right[row_idx - 1] == right[row_idx])
        breaks = lattice[~free]

        # between two neighboring breaks every lattice point is free, so the cells on both
        # sides stay the same: test the first unit cell of the piece to see if it is an edge.
        # a break that ends an edge piece is always a tag corner (L, X or outer); breaks that
        # only end non-edge pieces (e.g. +-4 on an interior line) never become segment ends.
        for lo, hi in pairwise(breaks):
            row = lo + 5  # cell row covering along in [lo, lo + 1]
            if left[row] != right[row]:
                ks.append(m - 5)
                los.append(lo)
                his.append(hi)
                white.append(right[row])  # +X side is the right-hand cell

    return (
        np.array(ks, dtype=float64),
        np.array(los, dtype=float64),
        np.array(his, dtype=float64),
        np.array(white, dtype=bool),
    )


def tag_edges_from_cells(cells: NDArray[bool_]) -> TagEdges:
    """edge segments for a padded 10x10 cell grid (True = white)."""
    kv, lov, hiv, wv = _vertical_segments(cells)  # lines X = k
    kh, loh, hih, wh = _vertical_segments(cells.T)  # lines Y = k (transpose swaps X and Y)

    line_v = np.column_stack((np.ones(kv.size), np.zeros(kv.size), -kv))
    line_h = np.column_stack((np.zeros(kh.size), np.ones(kh.size), -kh))

    edges = TagEdges(
        line=np.concatenate((line_v, line_h)),
        vertical=np.concatenate((np.ones(kv.size, bool), np.zeros(kh.size, bool))),
        corner_lo=np.concatenate((lov, loh)),
        corner_hi=np.concatenate((hiv, hih)),
        white_positive=np.concatenate((wv, wh)),
    )
    for arr in (
        edges.line,
        edges.vertical,
        edges.corner_lo,
        edges.corner_hi,
        edges.white_positive,
    ):
        arr.flags.writeable = False  # cached and shared between callers
    return edges


@cache
def tag_edges(tag_id: int) -> TagEdges:
    """Edge segments for one tag ID, computed once and cached."""
    return tag_edges_from_cells(generate_tag(tag_id))


def plot_tag_edges(tag_id: int) -> None:
    import matplotlib.pyplot as plt

    e = tag_edges(tag_id)
    plt.imshow(generate_tag(tag_id), cmap="gray", interpolation="nearest", extent=(-5, 5, 5, -5))
    for vert, wp, color, label in [
        (True, True, "tab:red", "X = k, white on +X"),
        (True, False, "tab:orange", "X = k, white on -X"),
        (False, True, "tab:blue", "Y = k, white on +Y"),
        (False, False, "tab:cyan", "Y = k, white on -Y"),
    ]:
        m = (e.vertical == vert) & (e.white_positive == wp)
        start, end = e.start[m], e.end[m]
        lines = plt.plot([start[:, 0], end[:, 0]], [start[:, 1], end[:, 1]], c=color, lw=2)
        if lines:
            lines[0].set_label(label)
    corners = np.concatenate((e.start, e.end))
    plt.scatter(corners[:, 0], corners[:, 1], s=12, c="k", zorder=3, label="corners")
    plt.gca().set_aspect("equal")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    plt.title(f"tag {tag_id}: {len(e.line)} edge segments")
    plt.xlabel("X (cells)")
    plt.ylabel("Y (cells)")
    plt.show()


if __name__ == "__main__":
    plot_tag_edges(7)
