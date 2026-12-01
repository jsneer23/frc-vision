from typing import Final

import numpy as np
from numpy import float64
from numpy.typing import NDArray

TAG_SIZE: Final = 6.5 * 2.54 / 100  # convert 6.5 inches to meters
N_BLACK: Final = 8  # cells across the black square (i.e. 4x4 grid)
N_CELLS: Final = 10  # cells across the full tag incl. white border (i.e. 5x5 grid)
C: Final = TAG_SIZE / N_BLACK  # cell size
S: Final = TAG_SIZE / 2  # half the black square

# (81, 2) list representation of the 9x9 lattice of corner points inside the black tag square
# each corner point is measured in meters, with the origin at the center, +X right, +Y down
_g = np.linspace(-S, S, N_BLACK + 1)
_xx, _yy = np.meshgrid(_g, _g)
LATTICE: Final[NDArray[float64]] = np.column_stack((_xx.ravel(), _yy.ravel()))
LATTICE.flags.writeable = False

# outer corners of the black tag square, clockwise as seen in the image:
# TL, TR, BR, BL  ->  (-4,-4), (4,-4), (4,4), (-4,4) in cell units.
# use these whenever tag corners are paired with image corners (DLT, scoring);
# OUTER_CORNER_MASK returns them in lattice order (TL, TR, BL, BR) instead.
_n = N_BLACK + 1  # lattice points per row
OUTER_CORNER_IDX: Final[NDArray[np.int_]] = np.array([0, N_BLACK, _n * _n - 1, _n * N_BLACK])
OUTER_CORNER_IDX.flags.writeable = False

TAG_CORNERS_M: Final[NDArray[float64]] = LATTICE[OUTER_CORNER_IDX]  # metres
TAG_CORNERS_M.flags.writeable = False
TAG_CORNERS_CELLS: Final[NDArray[float64]] = TAG_CORNERS_M / C  # cells
TAG_CORNERS_CELLS.flags.writeable = False
