import cv2
import matplotlib.pyplot as plt
import numpy as np
from numpy import bool_, float64
from numpy.typing import NDArray

from frc_vision.geometry import LATTICE, C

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


def plot_tag(tag_id: int) -> None:
    """
    plot given tag.
    """

    cells = generate_tag(tag_id)
    corners = tag_corner_points(tag_id)

    plt.imshow(cells, cmap="gray", interpolation="nearest", extent=(-5 * C, 5 * C, 5 * C, -5 * C))
    plt.scatter(corners[:, 0], corners[:, 1], s=8, c="red")
    plt.gca().set_aspect("equal")
    plt.show()


def corners_histogram() -> None:
    """
    generates histogram showing number of tags with som
    """
    n_tags = TAG_FAMILY.bytesList.shape[0]
    counts = np.array([count_corners(i) for i in range(n_tags)])

    plt.hist(counts, bins=np.arange(counts.min(), counts.max() + 2) - 0.5)
    plt.xlabel("corners per tag")
    plt.ylabel("number of tags")
    plt.show()


def main() -> None:
    corners = tag_corner_points(TAG_ID)
    print(corners)
    plot_tag(TAG_ID)
    corners_histogram()


if __name__ == "__main__":
    main()
