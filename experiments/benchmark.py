from typing import TYPE_CHECKING, Any, cast

import numpy as np
from datasets import load_dataset
from napa_vision import NapaDetector
from pupil_apriltags import Detection, Detector

from frc_vision.corner_homography import corner_homography
from frc_vision.inside_edges_homography import all_edge_homography
from frc_vision.render import Patch, project_all
from frc_vision.tag_geometry import TAG_CORNERS_CELLS

if TYPE_CHECKING:
    from collections.abc import Iterable

# photonvision returns corners in different pixel format and order
PV_ORDER = [1, 0, 3, 2]
PV_PIXEL_OFFSET = 0.5


def main() -> None:

    # load benchmark dataset
    data = load_dataset("zwatx/napa-apriltag-benchmark", revision="v1.1.0")

    # load other detectors for benchmarking
    napa = NapaDetector()
    photonvision = Detector(
        families="tag36h11", quad_decimate=2.0, quad_sigma=0.0, refine_edges=True, nthreads=1
    )

    # corner error result
    tag_type: list[str] = []
    errs: dict[str, list[float]] = {k: [] for k in ("photonvision", "napa", "outer", "inner")}

    for sample in cast("Iterable[dict[str, Any]]", data["main"]):
        # sample dataset has no tags sometimes
        if sample["num_tags"] == 0:
            continue

        # get true corners for each tag id in image
        all_true_corners = dict(zip(sample["tag_ids"], sample["corners"], strict=True))

        # convert image to ndarray
        image = np.asarray(sample["image"], dtype=np.uint8)
        # for the moment pass the whole image, may adjust later for time benchmarks
        img = Patch(image.astype(np.float64), 0, 0)

        # get photonvision tag detections
        detections = cast("list[Detection]", photonvision.detect(image))
        pv_corners = {}
        for t in detections:
            if t.corners is None:
                continue
            # adjust order and coordinate offset
            pv_corners[t.tag_id] = t.corners[PV_ORDER] - PV_PIXEL_OFFSET

        for tag in napa.detect(image):
            true_corners = all_true_corners.get(tag.tag_id)
            pv = pv_corners.get(tag.tag_id)

            if true_corners is None:
                continue

            try:
                outer_H = corner_homography(img, tag.corners)
                inside_H = all_edge_homography(img, tag.tag_id, outer_H)
            except ValueError:
                outer_H = None
                inside_H = None

            est_corners = {
                "napa": tag.corners,
                "outer": project_all(outer_H, TAG_CORNERS_CELLS) if outer_H is not None else None,
                "inner": project_all(inside_H, TAG_CORNERS_CELLS) if inside_H is not None else None,
                "photonvision": pv,
            }

            tag_type.append(sample["scenario"])

            for key, corners in est_corners.items():
                if corners is not None and len(corners) > 0:
                    errs[key].extend(np.linalg.norm(corners - true_corners, axis=1))

    print(f"{'method':<8}{'n':>8}{'rmse':>10}{'median':>10}{'p95':>10}{'max':>10}")
    for key, e in errs.items():
        e = np.asarray(e)
        if e.size == 0:
            print(f"{key:<8}{0:>8}   (no data)")
            continue
        rmse = np.sqrt(np.mean(e**2))
        med = np.median(e)
        p95 = np.percentile(e, 95)
        worst = e.max()
        print(f"{key:<8}{e.size:>8}{rmse:>10.4f}{med:>10.4f}{p95:>10.4f}{worst:>10.4f}")


if __name__ == "__main__":
    main()
