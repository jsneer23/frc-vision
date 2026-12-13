import os

from numpy.typing import NDArray

os.environ["HF_HUB_OFFLINE"] = "1"

from concurrent.futures import ProcessPoolExecutor
from typing import Any, Literal, TypedDict, cast

import cv2
import numpy as np
import pandas as pd
from custom_apriltag_detector import CustomAprilTagDetector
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
_eagle_eye = None

# type hints for results dict
Method = Literal["pv", "napa", "eagleeye", "inner"]


class Result(TypedDict):
    scenario: str
    method: Method
    err: float
    dx: float
    dy: float
    radial: float


# filter function to remove images w/o tags
def tag_in_image_filter(n: int) -> bool:
    return n > 0


# load data from benchmark dataset
def load_data() -> Dataset:
    data = load_dataset("zwatx/napa-apriltag-benchmark", revision="v1.1.0", split="main")
    return data.filter(tag_in_image_filter, input_columns="num_tags")


def eagleeye_detect(
    det: CustomAprilTagDetector, gray: NDArray[np.uint8]
) -> dict[int, NDArray[np.float64]]:
    out: dict[int, NDArray[np.float64]] = {}
    for d in det.run(np.ascontiguousarray(gray)):
        c = np.asarray(d.corners, dtype=np.float64).reshape(4, 2)
        out[int(d.tag_id)] = c[PV_ORDER] - PV_PIXEL_OFFSET
    return out


# init worker processes with data and each detector method
def _init_worker(
    data: Dataset,
) -> None:
    global _data, _napa, _pv, _eagle_eye

    cv2.setNumThreads(1)
    _data = data
    _napa = NapaDetector(min_tag_px=16)
    _pv = Detector(
        families="tag36h11", quad_decimate=2.0, quad_sigma=0.0, refine_edges=True, nthreads=1
    )
    _eagle_eye = CustomAprilTagDetector(
        "tag36h11",
        nthreads=1,
        quad_decimate=2.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
    )


# process a single frame at index i of the data
def process_frame(i: int) -> list[Result]:

    if _data is None or _napa is None or _pv is None or _eagle_eye is None:
        raise RuntimeError("call _init_worker() first")

    sample = _data[i]
    results: list[Result] = []

    # get true corners for each tag id in image
    z = zip(sample["tag_ids"], sample["corners"], strict=True)
    all_true_corners = {tid: np.asarray(c, dtype=np.float64) for tid, c in z}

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

    ee_corners: dict[int, NDArray[np.float64]] = eagleeye_detect(_eagle_eye, image)

    for tag in _napa.detect(image):
        true_corners = all_true_corners.get(tag.tag_id)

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
            "pv": pv_corners.get(tag.tag_id),
            "napa": tag.corners,
            "eagleeye": ee_corners.get(tag.tag_id),
            "inner": project_all(inside_H, TAG_CORNERS_CELLS) if inside_H is not None else None,
        }  # (4,) + = tag looks bigger

        # estimate tag center and compute unit vector from center to each corner
        outward = true_corners - true_corners.mean(axis=0)
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)

        for key, corners in est_corners.items():
            if corners is None or len(corners) == 0:
                continue

            d = corners - true_corners  # (4, 2) signed errors
            err = np.linalg.norm(d, axis=1)  # (4,) distances
            # project error measurement onto corner directions to estimate
            # if tag is consistently too large or small
            radial = (d * outward).sum(axis=1)  # (4,) + = tag looks bigger

            for k in range(4):
                results.append(
                    {
                        "scenario": str(sample["scenario"]),
                        "method": key,
                        "err": float(err[k]),
                        "dx": float(d[k, 0]),
                        "dy": float(d[k, 1]),
                        "radial": float(radial[k]),
                    }
                )

    return results


def p95(s: pd.Series) -> float:
    return float(s.quantile(0.95))


def summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    s = df.groupby(keys, observed=True)["err"].agg(["count", "median", p95, "max"])
    s["n_tags"] = s["count"] // 4
    return s.drop(columns="count")


def main() -> None:

    from pathlib import Path

    data = load_data()
    n = len(data)
    results: list[Result] = []

    with ProcessPoolExecutor(
        max_workers=os.cpu_count(), initializer=_init_worker, initargs=(data,)
    ) as ex:
        for r in ex.map(process_frame, range(n), chunksize=16):
            results.extend(r)

    df = pd.DataFrame(results)

    # set results printing order
    METHOD_ORDER = ["pv", "eagleeye", "napa", "inner"]
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)

    summary = summarize(df, ["scenario", "method"])
    overall = summarize(df, ["method"])

    overall.index = pd.MultiIndex.from_product(
        [["all"], overall.index], names=["scenario", "method"]
    )

    summary["n_tags"] = summary["n_tags"].astype("Int64")
    summary = summary[["n_tags", "median", "p95", "max"]]

    summary = pd.concat([summary, overall])
    bias = df.groupby(["scenario", "method"], observed=True)[["dx", "dy", "radial"]].mean()

    text = "\n".join(
        [
            summary.to_string(float_format="{:.3f}".format),
            "",
            bias.to_string(float_format="{:.4f}".format),
        ]
    )

    print(text)
    file = Path(__file__).parent / "benchmark_results.txt"
    Path(file).write_text(text + "\n")


if __name__ == "__main__":
    main()
