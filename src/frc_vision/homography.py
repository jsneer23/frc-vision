import numpy as np
from numpy import float64
from numpy.typing import NDArray

Point = tuple[float, float]

# camera intrinsics matrix
DEFAULT_K = np.array([[914.17, 0, 667.64], [0, 914.60, 396.03], [0, 0, 1]])
DEFAULT_K.flags.writeable = False
DEFAULT_T = np.array([0, 0, 1.0])
DEFAULT_T.flags.writeable = False


def make_H(  # noqa: N802
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
    t: NDArray[float64] = DEFAULT_T,
    K: NDArray[float64] = DEFAULT_K,
) -> NDArray[float64]:
    """
    creates a "true" homography matrix for a tag at position t facing the camera.

    rotations are measured extrinsically on the camera axis and are applied
    in order of roll -> pitch -> yaw

    the camera axes are defined as follows:
    +X is right, +Y is down, +Z is out of the camera

    the tag axes (as viewed from the camera w/o rotation) are defined as follows:
    +X is,right +Y is down, +Z out from the camera into the tag (so +Z is behind the tag)

    roll_deg: rotation about cameras's Z axis (degrees)
    pitch_deg: rotation about cameras's X axis (degrees)
    yaw_deg: rotation about cameras's Y axis (degrees)

    t: translation vector (defaults to DEFAULT_T = (0, 0, 1.0))
    K: camera intrinsics matrix (defaults to DEFAULT_K, a real intrinsics matrix from photonvision)

    returns: 3x3 homography matrix
    """

    # 3d rotation matrix
    roll = np.deg2rad(roll_deg)
    pitch = np.deg2rad(pitch_deg)
    yaw = np.deg2rad(yaw_deg)

    Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]]
    )
    Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])

    # apply transforms on camera axis in order of roll, pitch, then yaw.
    # ignoring Rz for the moment, notice that Ry applies the yaw on the camera axis, then if we
    # let M = RyRxRy^T then MRy applies the pitch on the tag axis (after the yaw is applied on the
    # camera axis) by rotating the tag back to the original location (Rt^T), applying the camera
    # axis oriented pitch, then rotating the tag back to the Ry yaw rotation.
    # notice we have MRy = RyRxRy^TRy = RyRx, which is the same as applying the pitch on the camera
    # axis and then the yaw on the camera axis.
    R = Ry @ Rx @ Rz

    # [r1 r2 t] extrinsics matrix
    rrt = np.column_stack((R[:, :2], t))

    # homography
    return K @ rrt


def project(H: NDArray[float64], x: float, y: float) -> Point:
    pixels = [x, y, 1] @ H.T
    uv = pixels[:2] / pixels[2]
    return float(uv[0]), float(uv[1])


def project_all(H: NDArray[float64], points: NDArray[float64]) -> NDArray[float64]:
    # np.array([project(H, x, y) for x, y in points]) is slower approach
    q = np.column_stack((points, np.ones(len(points)))) @ H.T
    # divides all the points by the 3rd column to return the pixel
    return q[:, :2] / q[:, 2:3]


def dlt(tag_pts: NDArray[float64], img_pts: NDArray[float64]) -> NDArray[float64]:
    rows = []
    for (x, y), (u, v) in zip(tag_pts, img_pts, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    A = np.array(rows)

    H_est = np.linalg.svd(A).Vh[-1].reshape(3, 3)

    return H_est
