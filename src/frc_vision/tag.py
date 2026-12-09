import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from numpy import bool_, float64
from numpy.typing import NDArray

from frc_vision.tag_geometry import LATTICE, C

TAG_FAMILY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
TAG_ID = 7


def generate_tag(tag_id: int) -> NDArray[np.bool_]:
    """
    generates a 10x10 boolean array representing a tag with a padded 1 cell border
    True = white, False = black
    """
    cells = cv2.aruco.generateImageMarker(TAG_FAMILY, tag_id, 8, borderBits=1) > 127
    cells = np.pad(cells, 1, constant_values=True)
    cells = np.rot90(cells, 2)

    return cells  # returns a (10, 10) boolean array representing a tag


def tag_corner_points(tag_id: int) -> NDArray[float64]:
    """
    returns the (x, y) coordinates of all corners of a tag, in meters (taken from LATTICE).
    origin is at the center of the tag, +X is right and +Y is down.
    in cell units the padded 10x10 tag spans -5...5 and the black square -4...4.
    """
    corner_matrix = tag_corner_matrix(tag_id)  # (9,9) bool. True when lattice point is tag corner
    corner_mask = corner_matrix.ravel()  # (81,) boolean mask for tag corners

    # return an (N, 2) array of corner points, where N is the number of corners in this tag
    return LATTICE[corner_mask]


def tag_corner_matrix(tag_id: int) -> NDArray[bool_]:
    """
    returns a 9x9 boolean array indicating which lattice points are corner points
    of the given tag id.
    """
    # generate tag
    cells = generate_tag(tag_id)
    # convert boolean array to integer array
    # enables addition n = a + b + c + d
    cells = np.asarray(cells, dtype=int)

    # each lattice point in the 10x10 tag is surrounded by 4 cells
    # namely, top-left, bottom-left, top-right, bottom-right
    a = cells[:-1, :-1]  # top-left
    b = cells[1:, :-1]  # bottom-left
    c = cells[:-1, 1:]  # top-right
    d = cells[1:, 1:]  # bottom-right

    # sum up the number of white cells surrounding each lattice point
    n = a + b + c + d
    # calculate if the cells diagonally across from one another are the same
    diagonal = (a == d) & (b == c)
    # determine if this is a corner in the image
    corner = (n == 1) | (n == 3) | ((n == 2) & diagonal)

    return corner  # (9, 9) boolean array


def count_corners(tag_id: int) -> int:
    """
    returns total number of corners in a given tag
    """

    # (N, 2) array of corner points, where N is the number of corners in this tag
    corners = tag_corner_points(tag_id)

    return len(corners)


def plot_tag_with_corners(tag_id: int, ax: Axes | None = None) -> None:
    """
    draws a tag in cell units (+X right, +Y down) with its corner points in red.

    ax: axes to draw into; None uses the current axes. the caller shows or saves the figure.
    """
    ax = ax or plt.gca()
    cells = generate_tag(tag_id)
    corners = tag_corner_points(tag_id) / C  # meters -> cells

    # the 10x10 grid includes the white border, so it spans -5..5 cells (black square: -4..4).
    # extent is (left, right, bottom, top): bottom = 5, top = -5 puts +Y down
    ax.imshow(cells, cmap="gray", interpolation="nearest", extent=(-5, 5, 5, -5))
    ax.scatter(corners[:, 0], corners[:, 1], s=8, c="red")
    ax.set_aspect("equal")
    ax.set_title(f"Tag ID {tag_id}: {len(corners)} corners")


def plot_tag_with_axes(tag_id: int, ax: Axes | None = None) -> None:
    """
    draws a tag in cell units (+X right, +Y down) with the tag's X and Y axes from its center
    and the four outer corners labeled with their coordinates.

    ax: axes to draw into; None uses the current axes. the caller shows or saves the figure.
    """
    ax = ax or plt.gca()
    cells = generate_tag(tag_id)

    # the 10x10 grid includes the white border, so it spans -5..5 cells (black square: -4..4).
    # extent is (left, right, bottom, top): bottom = 5, top = -5 puts +Y down
    ax.imshow(cells, cmap="gray", interpolation="nearest", extent=(-5, 5, 5, -5))

    # tag axes from the center: +X right, +Y down
    arrow = {"arrowstyle": "-|>", "lw": 2, "mutation_scale": 15}
    ax.annotate("", xy=(3, 0), xytext=(0, 0), arrowprops={**arrow, "color": "red"})
    ax.annotate("", xy=(0, 3), xytext=(0, 0), arrowprops={**arrow, "color": "limegreen"})
    ax.text(3.2, 0, "X", color="red", fontsize=13, va="center", fontweight="bold")
    ax.text(0, 3.2, "Y", color="limegreen", fontsize=13, ha="center", va="top", fontweight="bold")

    # outer corners, labeled inward so the text sits on the black square
    corners = np.array([(-4, -4), (4, -4), (4, 4), (-4, 4)])
    ax.scatter(corners[:, 0], corners[:, 1], s=25, c="red", zorder=3)
    for x, y in corners:
        top = y < 0  # +Y is down, so y = -4 is the top edge
        ax.annotate(
            f"({x}, {y})",
            (x, y),
            xytext=(0, 5 if top else -5),  # points; positive is up on screen
            textcoords="offset points",
            ha="center",
            va="bottom" if top else "top",
            fontsize=10,
        )

    ax.set_aspect("equal")
    ax.set_xlabel("X (cells)")
    ax.set_ylabel("Y (cells)")
    ax.set_title(f"Tag ID {tag_id} (Tag Coordinate System)")


def corners_histogram(ax: Axes | None = None) -> None:
    """
    histogram of how many corners each tag in the 36h11 family has.

    ax: axes to draw into; None uses the current axes. the caller shows or saves the figure.
    """
    ax = ax or plt.gca()
    n_tags = TAG_FAMILY.bytesList.shape[0]
    counts = np.array([count_corners(i) for i in range(n_tags)])

    # one bar per whole number of corners: bin edges halfway between integers
    ax.hist(counts, bins=np.arange(counts.min(), counts.max() + 2) - 0.5)
    ax.set_title("36h11 Tag Family")
    ax.set_xlabel("Corners per Tag")
    ax.set_ylabel("Number of Tags")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # corner counts are whole numbers


def main() -> None:
    fig, (ax_tag, ax_hist) = plt.subplots(1, 2, figsize=(10, 4.5))
    plot_tag_with_corners(TAG_ID, ax=ax_tag)
    corners_histogram(ax=ax_hist)
    fig.tight_layout()
    plt.show()

    plot_tag_with_axes(7)
    plt.show()


if __name__ == "__main__":
    main()
