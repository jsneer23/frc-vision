import numpy as np
import pytest
from numpy import float64
from numpy.typing import NDArray

from frc_vision.geometry import C
from frc_vision.homography import make_H
from frc_vision.profile import image_lines, measure_edge_points, sample_profiles
from frc_vision.render import Patch, compose_frame, render_tag
from frc_vision.tag import generate_tag
from frc_vision.tag_edges import tag_edges

POSES = [
    ((0, 0, 0), (0.0, 0.0, 1.0)),  # frontal
    ((0, 0, 60), (0.0, 0.0, 1.0)),  # yaw only
    ((0, 40, 60), (0.0, 0.0, 1.0)),  # pitch + yaw, ~42° skew
    ((10, 50, 60), (0.0, 0.0, 1.0)),  # roll + pitch + yaw, ~56° skew
    ((2, 10, -20), (0.3, -0.2, 2.0)),  # off-center
    ((0, 0, 0), (0.0, 0.0, 5.0)),  # far: ~4 px cells, hw 2
]


def _h_cells(angles: tuple[int, int, int], t: tuple[float, ...]) -> NDArray[float64]:
    H = make_H(*angles, t=np.array(t)) @ np.diag([C, C, 1.0])
    return H / H[2, 2]


def _ramp_patch() -> Patch:
    # brightness 2u + 3v + 1 in full-image coordinates, in a patch offset by (u0, v0) = (100, 50).
    # bilinear interpolation reproduces a linear function exactly, so sampled values are exact.
    v, u = np.mgrid[0:40, 0:60].astype(float)
    return Patch(2.0 * (u + 100) + 3.0 * (v + 50) + 1.0, 100, 50)


def test_sample_profiles_reads_the_right_pixels() -> None:
    img = _ramp_patch()
    centers = np.array([[120.0, 70.0], [130.3, 61.7]])
    dirs = np.array([[1.0, 0.0], [0.6, -0.8]])
    samples, values = sample_profiles(img, centers, dirs, half_width=3.0)

    assert samples.shape == (2, 25, 2)  # 2 * 3 / 0.25 + 1 = 25 samples
    assert values.shape == (2, 25)
    assert np.allclose(samples[:, 12], centers)  # middle sample is the center
    assert np.allclose(samples[:, 0], centers - 3.0 * dirs)  # ends at center -+ hw * dir
    assert np.allclose(samples[:, -1], centers + 3.0 * dirs)
    expected = 2.0 * samples[..., 0] + 3.0 * samples[..., 1] + 1.0
    assert np.allclose(values, expected, atol=1e-2)  # float32 inside cv2.remap


def test_sample_profiles_refuses_samples_outside_the_image() -> None:
    img = _ramp_patch()  # covers u in [100, 159], v in [50, 89]
    with pytest.raises(ValueError, match="outside"):
        sample_profiles(img, np.array([[101.0, 70.0]]), np.array([[1.0, 0.0]]), half_width=3.0)


def test_sample_profiles_with_no_profiles() -> None:
    samples, values = sample_profiles(_ramp_patch(), np.empty((0, 2)), np.empty((0, 2)), 2.0)
    assert samples.shape == (0, 17, 2)
    assert values.shape == (0, 17)


@pytest.mark.parametrize(("angles", "t"), POSES)
def test_edge_points_lie_on_their_true_lines(
    angles: tuple[int, int, int], t: tuple[float, ...]
) -> None:
    # noise-free render, planned with the true H: every edge point should be within the
    # pixel-locking bias (~0.09 px) of the true image line of the tag line it carries
    H = _h_cells(angles, t)
    e = tag_edges(7)
    frame = compose_frame([render_tag(H @ np.diag([1 / C, 1 / C, 1.0]), generate_tag(7))])
    ep = measure_edge_points(frame, e, H)

    assert len(ep.points) > 0.8 * ep.n_sampled  # nearly every sampled profile finds its edge
    assert np.array_equal(ep.lines, e.line[ep.seg])

    true_lines = image_lines(H, ep.lines)
    dist = np.einsum("ij,ij->i", true_lines[:, :2], ep.points) + true_lines[:, 2]
    assert np.abs(dist).max() < 0.15


def test_half_width_follows_cell_size() -> None:
    e = tag_edges(7)
    near = _h_cells((0, 0, 0), (0.0, 0.0, 1.0))
    far = _h_cells((0, 0, 0), (0.0, 0.0, 5.0))
    for H, expected in ((near, 3.0), (far, 2.0)):
        frame = compose_frame([render_tag(H @ np.diag([1 / C, 1 / C, 1.0]), generate_tag(7))])
        assert measure_edge_points(frame, e, H).half_width == expected
    # and it can be forced
    frame = compose_frame([render_tag(near @ np.diag([1 / C, 1 / C, 1.0]), generate_tag(7))])
    assert measure_edge_points(frame, e, near, half_width=2.0).half_width == 2.0
