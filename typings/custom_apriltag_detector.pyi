from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

class Detection:
    tag_id: int
    hamming: int
    rotation: int
    decision_margin: float
    corners: Sequence[float]  # 8 values: x0, y0, ..., x3, y3
    center: Sequence[float]  # 2 values
    homography: Sequence[float]  # 9 values

class CustomAprilTagDetector:
    def __init__(
        self,
        families: str = "tag36h11",
        nthreads: int = 1,
        quad_decimate: float = 2.0,
        quad_sigma: float = 0.0,
        refine_edges: int = 1,
        decode_sharpening: float = 0.25,
    ) -> None: ...
    def run(
        self,
        gray: NDArray[np.uint8],
        *,
        source_map: Sequence[float] | None = None,
        source_shape: tuple[int, int] | None = None,
    ) -> list[Detection]: ...
