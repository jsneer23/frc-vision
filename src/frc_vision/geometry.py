from typing import Final

import numpy as np
from numpy import bool_, float64
from numpy.typing import NDArray

TAG_SIZE: Final = 6.5 * 2.54 / 100  # convert 6.5 inches to meters
N_BLACK: Final = 8  # cells across the black square (i.e. 4x4 grid)
N_CELLS: Final = 10  # cells across the full tag incl. white border (i.e. 5x5 grid)
C: Final = TAG_SIZE / N_BLACK  # cell size
S: Final = TAG_SIZE / 2  # half the black square

# (81, 2) list representation of the 9x9 lattice of corner points inside the black tag square
# each corner point is measured in cell units, with the origin at the center, +X right, +Y down
_g = np.linspace(-S, S, N_BLACK + 1)
_xx, _yy = np.meshgrid(_g, _g)
LATTICE: Final[NDArray[float64]] = np.column_stack((_xx.ravel(), _yy.ravel()))
LATTICE.flags.writeable = False

# (81, 1) boolean mask giving the tags's 4 outer corners when used as a mask over LATTICE
# i.e. LATTICE[OUTER_CORNER_MASK] yields the 4 outer corners of the tag, namely
# [[-S, -S], [S, -S], [S, S], [-S, S]]
OUTER_CORNER_MASK: Final[NDArray[bool_]] = np.zeros(LATTICE.shape[0], dtype=bool)
OUTER_CORNER_MASK[[0, N_BLACK, N_BLACK * (N_BLACK + 1), -1]] = True
OUTER_CORNER_MASK.flags.writeable = False
