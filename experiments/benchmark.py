import os

os.environ["HF_HUB_OFFLINE"] = "1"

from concurrent.futures import ProcessPoolExecutor
from typing import Any, Literal, TypedDict, cast

import cv2
import numpy as np
import pandas as pd
from datasets import Dataset, load_dataset, logging
from napa_vision import NapaDetector
from pupil_apriltags import Detection, Detector

from frc_vision.corner_homography import corner_homography  # , fit_corner_homography
from frc_vision.inside_edges_homography import all_edge_homography
from frc_vision.render import Patch, project_all
from frc_vision.tag_geometry import TAG_CORNERS_CELLS

# hide dataset warnings
logging.set_verbosity_error()

# photonvision returns corners in different pixel format and order
# from rest of the tag detectors
PV_ORDER = [1, 0, 3, 2]
PV_PIXEL_OFFSET = 0.5

# each worker process gets its own copies of these, set up once by _init_worker
_data: Dataset | None = None
_napa = None
_pv = None

# type hints for results dict
Method = Literal["photonvision", "napa", "inner"]


class Result(TypedDict):
    scenario: str
    method: Method
    err: float


# filter function to remove images w/o tags
def tag_in_image_filter(n: int) -> bool:
    return n > 0


# load data from benchmark dataset
def load_data() -> Dataset:
    data = load_dataset("zwatx/napa-apriltag-benchmark", revision="v1.1.0", split="main")
    return data.filter(tag_in_image_filter, input_columns="num_tags")


# init worker processes with data and each detector method
def _init_worker(
    data: Dataset,
) -> None:
    global _data, _napa, _pv

    cv2.setNumThreads(1)
    _data = data
    _napa = NapaDetector()
    _pv = Detector(
        families="tag36h11", quad_decimate=2.0, quad_sigma=0.0, refine_edges=True, nthreads=1
    )


# process a single frame at index i of the data
def process_frame(i: int) -> list[Result]:

    if _data is None or _napa is None or _pv is None:
        raise RuntimeError("call _init_worker() first")

    sample = _data[i]
    results: list[Result] = []

    # get true corners for each tag id in image
    all_true_corners = dict(zip(sample["tag_ids"], sample["corners"], strict=True))

    # convert image to ndarray
    image = np.asarray(sample["image"], dtype=np.uint8)
    # for the moment pass the whole image, may adjust later for time benchmarks
    img = Patch(image.astype(np.float64), 0, 0)

    # get photonvision tag detections
    detections = cast("list[Detection]", _pv.detect(image))
    pv_corners = {}
    for t in detections:
        if t.corners is None:
            continue
        # adjust order and coordinate offset
        pv_corners[t.tag_id] = t.corners[PV_ORDER] - PV_PIXEL_OFFSET

    for tag in _napa.detect(image):
        true_corners = all_true_corners.get(tag.tag_id)
        pv = pv_corners.get(tag.tag_id)

        if true_corners is None:
            continue

        try:
            # outer_H = fit_corner_homography(img, tag.corners)
            napa_H = corner_homography(tag.corners)
            inside_H = all_edge_homography(img, tag.tag_id, napa_H)
        except ValueError:
            # outer_H = None
            inside_H = None

        est_corners: dict[Method, Any] = {
            "photonvision": pv,
            "napa": tag.corners,
            # "outer": project_all(outer_H, TAG_CORNERS_CELLS) if outer_H is not None else None,
            "inner": project_all(inside_H, TAG_CORNERS_CELLS) if inside_H is not None else None,
        }

        for key, corners in est_corners.items():
            if corners is not None and len(corners) > 0:
                for e in np.linalg.norm(corners - true_corners, axis=1):
                    results.append({"scenario": sample["scenario"], "method": key, "err": float(e)})

    return results


def main() -> None:

    data = load_data()
    n = len(data)
    results: list[Result] = []

    with ProcessPoolExecutor(
        max_workers=os.cpu_count(), initializer=_init_worker, initargs=(data,)
    ) as ex:
        for r in ex.map(process_frame, range(n), chunksize=16):
            results.extend(r)

    def p95(s: pd.Series) -> float:
        return float(s.quantile(0.95))

    df = pd.DataFrame(results)

    # set results printing order
    METHOD_ORDER = ["photonvision", "outer", "napa", "inner"]
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)

    summary = df.groupby(["scenario", "method"])["err"].agg(["count", "median", p95, "max"])

    overall = df.groupby("method", observed=True)["err"].agg(["count", "median", p95, "max"])
    overall.index = pd.MultiIndex.from_product(
        [["all"], overall.index], names=["scenario", "method"]
    )
    summary = pd.concat([summary, overall])

    print(summary.to_string())


if __name__ == "__main__":
    main()
