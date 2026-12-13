"""
fits one homography to edge points from every visible edge of a tag

general idea is that once you know the outer corners of a tag and the tag_id, you
"know" where internal horizontal and vertical edges occur in the image. (i.e. you can compute
a homography H_0 based on the corners and then use it to project the lines into the image frame).

previously, we profiled along the tag edges to estimate a line equation and then found the corners
at the line intersections. here we "know" where the line is, say X=-2 (or Y=4 for horizontal).
we can sample profiles along the line in the image and come up with a series of estimates (u_i, v_i)
for points on that line. we know H[x, y, 1] = s[u, v, 1] for some scale factor s. so if we let
G = H^-1 then G[u, v, 1] = [x', y', w'] where x = x'/w' and y = y'/w'. if we write this out we see

g11 u + g12 v + g13 = x'
g21 u + g22 v + g23 = y'
g31 u + g32 v + g33 = w'

since s is some arbitrary scaling factor, we need to divide out w' and get

(g11 u + g12 v + g13) / (g31 u + g32 v + g33) = x
(g21 u + g22 v + g23) / (g31 u + g32 v + g33) = y

when you rearrange you get:

g11*u + g12*v + g13*1 + g21*0 + g22*0 + g23*0 - g31 ux - g32 vx - g33x = 0
g11 0 + g12 0 + g13 0 + g21*u + g22*v + g23*1 - g31 uy - g32 vy - g33y = 0

since this is an estimate for the line X=-2, we don't know the exact y position on the tag the (u,v)
estimate represents, we only know X=-2. the inverse is true for Y=4, so only one of the derived
equations above is used per profile, unlike our corner estimates. each profile estimate generates a
single row in our dlt matrix A where Ag = 0 and g = [g11 g12 ... g33].

more formally, each edge point p = (u, v, 1) lies on a known tag line L = (1, 0, -k) for X = k
or (0, 1, -k) for Y = k, but its position along that line is unknown. mapping it back to the tag
with G = H^-1 must land on L:

    L^T (G p) = 0

which is one equation per point. notice rows in matrix A above are exactly the Kronecker product
np.kron(L, p) where L = (1, 0, -k) and p = (u, v, 1), hence L^T (G p) is one row of Ag.

now consider

L^T G p = 0
(L^TG)p = 0
(G^TL)^Tp = 0

if we let l = (G^TL) then l is the tag line in the image (since l^T p = 0). if we let
l = (l_1, l_2, l_3) then l^Tp = l_1 u + l_2 v + l_3 and the formula for the residual distance
(in pixels) between points p and the fitted line l is:

d = (l_1 u + l_2 v + l_3) / √(l_1 ^ 2 + l_2 ^ 2) = (l^Tp) / |(l_1, l_2)|

which tells us

l^Tp = d * |(l_1, l_2)|

recalling that L^T G p = l^Tp is a row of Ag, suppose we fit some G^hat. notice the fit residuals
are not the residual pixel distance d between the point and then line. instead each fit residual is
multiplied by scale factor |(l_1, l_2)|, which is different for each line in the image and is a
function of the fit G^hat.

you can iteratively solve this with SVD by fitting a G^hat, computing the line in the image l,
getting the value |(l_1, l_2)|, and dividing each row of A by the respective |(l_1, l_2)|. when
you fit again, the residuals are now "distances", although from the previous fit once the G^hats
converge.

the other option is gauss-newton. our minimization target d can be written as

d = l^Tp / |(l_1, l_2)|

but like before this is non-linear in our input G.

d_i(θ + δ) ≈ d_i(θ) + ∇d_i · δ_i = d(θ) + J δ

lets compute the detivative of d. recalling that l = (G^TL), that l_1 and l_2 are the first
two components of l, and that g_jk is the jk entry of G, there are two partials: ∂d/∂l_k and
∂l_k/∂g_jk.

begin with first partial. set d = f(x) / g(x) where f(x) = l^Tp and g(x) = |(l_1, l_2)| =
(l_1^2 + l_2^2)^(1/2). for ease of notation let g(x) = n.

∂f/∂l_k = p_k (the kth coordinate of image point p)
∂g/∂l_k = (1/2n) * 2l_k = l_k / n for k = 1,2 and 0 for k = 3

apply the quotient rule where d = l^Tp / n like before and m_k = l_k / n

∂d/∂l_k = (p_k * n - l^Tp * l_k / n) / n^2
        = (p_k - d m_k) / n

now for the second partial ∂l_k/∂g_jk. each entry of l = G^TL is

l_k = g_1k L_1 + g_2k L_2 + g_3k L_3

this tells us

∂l_k/∂g_jk = L_j

and

∂d/∂g_jk = L_j * (p_k - d m_k) / n

since we fix g_33 = 1 our jacobian matrix is a K x 8 matrix

        g_11        g_12          ...         g_31        g_32
p_1  [ ∂d_1/∂g_11  ∂d_1/∂g_12     ...      ∂d_1/∂g_31  ∂d_1/∂g_32 ]
p_2  [ ∂d_2/∂g_11  ∂d_2/∂g_12     ...      ∂d_2/∂g_31  ∂d_2/∂g_32 ]
...  [    ...         ...         ...         ...         ...     ]
p_K  [ ∂d_K/∂g_11  ∂d_K/∂g_12     ...      ∂d_K/∂g_31  ∂d_K/∂g_32 ]
"""

from dataclasses import dataclass

import numpy as np
from numpy import float64
from numpy.typing import NDArray

from frc_vision.profile import measure_edge_points
from frc_vision.render import Patch
from frc_vision.tag_edges import tag_edges


def hartley_transform(points: NDArray[float64]) -> NDArray[float64]:
    """
    3x3 similarity T that moves the points' centroid to the origin and scales them so their
    average distance from it is sqrt(2).

    image coordinates are hundreds of px while the tag lines' entries are {-4,...,4}, so the
    columns of the fit matrix would differ in scale by orders of magnitude. some entries of
    G = [g11...g33] would be on the order of 10 and others would be on the order of .0003 and
    so the constraint |g| = 1 treats a change of .001 as equally costly despite some entries of
    g moving the line much fruther in the image frame than others.

    the matrix that scales and centers is
    T = [ s  0  -s*c[0]
          0  s  -s*c[1]
          0  0     1
        ]
    """
    c = points.mean(axis=0)
    mean_dist = np.linalg.norm(points - c, axis=1).mean()
    s = np.sqrt(2.0) / mean_dist
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def _homogeneous(points: NDArray[float64]) -> NDArray[float64]:
    """convert (K, 2) -> (K, 3) by appending a column of ones"""
    return np.column_stack((points, np.ones(len(points))))


def _check_lines(lines: NDArray[float64]) -> None:
    """
    raise error if there are < 2 distinct vertical and < 2 distinct horizontal tag lines
    """
    # [:, 0] gives first component
    # given vertical lines are of form l = (1, 0, k) this gets vertical lines
    vertical = lines[:, 0] != 0
    # gets unique third coordinates k of l = (1, 0, k)
    n_vertical = len(np.unique(lines[vertical, 2]))
    n_horizontal = len(np.unique(lines[~vertical, 2]))
    if n_vertical < 2 or n_horizontal < 2:
        raise ValueError(
            f"need >= 2 vertical and >= 2 horizontal lines, got {n_vertical} and {n_horizontal}"
        )


def _svd_fit_normalized(p: NDArray[float64], lines: NDArray[float64]) -> NDArray[float64]:
    """
    the SVD fit Ag = 0 where g = [g11...g33] and L^T G p = l^Tp is a row of Ag.

    recall this minimzes residuals l^Tp = d * |(l_1, l_2)| instead of perpendicular residuals d
    """
    # compute np.kron(L, p) for all points k
    A = (lines[:, :, None] * p[:, None, :]).reshape(-1, 9)  # k x 9
    # g' minimizes |A g'| with |g'| = 1: the right singular vector of the smallest singular value
    return np.linalg.svd(A, full_matrices=False).Vh[-1].reshape(3, 3)


def svd_homography(points: NDArray[float64], lines: NDArray[float64]) -> NDArray[float64]:
    """
    points: (K, 2) edge points in px, e.g. EdgePoints.points
    lines: (K, 3) tag line (cells) each point lies on, e.g. EdgePoints.lines

    returns H: (3, 3) homography (cells -> pixels), normalized so H[2, 2] = 1.

    this is the SVD fit Ag = 0 where g = [g11...g33] and L^T G p = l^Tp is a row of Ag.
    recall this minimzes residuals l^Tp = d * |(l_1, l_2)| instead of perpendicular residuals d

    points are hartley normalized before fit and then G is returned to scale and inverted to yield H

    needs at least 2 different vertical lines (X = k) and 2 different horizontal lines (Y = k):
    points on one line only fix that line's image (2 numbers), and G has 8 degrees of freedom.
    """
    _check_lines(lines)

    # hartley normalization of the edge points
    # points as column vector are (3 x 1) and transform is Tp
    # but _homogeneous(points) are k * 3 and so transform is T^T
    T = hartley_transform(points)
    G_norm = _svd_fit_normalized(_homogeneous(points) @ T.T, lines)

    # undo the normalization: G p = G' p' = G' T p for every p, so G = G' T
    H = np.linalg.inv(G_norm @ T)
    return H / H[2, 2]


def perpendicular_residuals(
    G: NDArray[float64], p: NDArray[float64], lines: NDArray[float64]
) -> NDArray[float64]:
    """
    signed perpendicular distance from each point to its image line, in the units of p.

    namely,  d = (l^Tp) / |(l1, l2)|

    G: (3, 3) pixels -> cells (any scale)
    p: (K, 3) homogeneous image points (third entry 1)
    lines: (K, 3) tag line of each point

    returns (K, ) vector of residuals perpendicular to image line
    """
    # lines = L^T so img line l = L^TG
    l = lines @ G  # (K, 3) image lines, not normalized  # noqa: E741
    # l^Tp computed with einsum. "ij,ij->i" is the row wise dot product
    lTp = np.einsum("ij,ij->i", l, p)
    # norm |(l1, l2)|
    norm = np.linalg.norm(l[:, :2], axis=1)

    return lTp / norm


def image_edge_normal_polarity(
    G: NDArray[float64], lines: NDArray[float64], dirs: NDArray[float64]
) -> NDArray[float64]:
    """
    m^Tu per point: +1 or -1, which side of its line is black (in the image).

    G: (3, 3) pixels -> cells homograpy (i.e. H^-1)
    lines: (K, 3) tag line of each point
    dirs: (K, 2) unit profile direction of each point, white -> black

    returns (K, ) cell color direction of edge normal (+1 points towards black, -1 towards wite)
    """
    # compute normal of each tag line in image
    l = lines @ G  # noqa: E741
    m = l[:, :2] / np.linalg.norm(l[:, :2], axis=1, keepdims=True)

    # return dot product with dirs to yield approx +/- 1
    # (dot product of unit vectors returns angle theta between them)
    return np.einsum("ij,ij->i", m, dirs)


def biased_residuals(
    G: NDArray[float64],
    p: NDArray[float64],
    lines: NDArray[float64],
    dirs: NDArray[float64],
    b: float,
) -> NDArray[float64]:
    """
    bias each residual b pixels away from black side towards white side of edge

    G: (3, 3) pixels -> cells (any scale)
    p: (K, 3) homogeneous image points (third entry 1)
    lines: (K, 3) tag line of each point
    dirs: (K, 2) unit profile direction of each point, white -> black
    b: shared edge shift toward the black side, in the units of p

    returns (K, ) vector of residuals perpendicular to image line
    """
    return perpendicular_residuals(G, p, lines) - b * image_edge_normal_polarity(G, lines, dirs)


def jacobian(G: NDArray[float64], p: NDArray[float64], lines: NDArray[float64]) -> NDArray[float64]:
    """
    ∂d/∂g_jk = L_j * (p_k - d m_k) / n
    l = G^TL = img_lines
    d = l^Tp / n
    m = (l_1, l_2, 0) / n
    n = |(l_1, l_2)|
    """
    img_lines = lines @ G  # (K, 3)
    n = np.linalg.norm(img_lines[:, :2], axis=1)  # (K, )
    d = np.einsum("ij,ij->i", img_lines, p) / n  # (K, )
    m = np.column_stack((img_lines[:, :2] / n[:, None], np.zeros(len(n))))  # (K, 3)
    f = p - d[:, None] * m  # (K,3) - (K, ) * (K, 3) = (K, 3)
    return (lines[:, :, None] * f[:, None, :]).reshape(-1, 9) / n[:, None]


@dataclass(frozen=True)
class GaussNewtonReport:
    rms_px: tuple[float, ...]  # RMS distance (px) of the start, then after each iteration
    iterations: int  # steps taken
    converged: bool  # the last step was below tol (or no step could improve the fit)
    bias_px: float = 0.0  # fitted shift of every edge toward its black side, px


def _fit_gauss_newton_homography(
    points: NDArray[float64],
    lines: NDArray[float64],
    *,
    H_init: NDArray[float64] | None = None,
    max_iter: int = 10,
    tol: float = 1e-10,
    dirs: NDArray[float64] | None = None,
    bias_prior: float = 1e-3,
) -> tuple[NDArray[float64], GaussNewtonReport]:
    """
    gauss-newton fit of the homography: minimizes the sum of squared perpendicular pixel
    distances from each edge point to the image of its tag line

    points: (K, 2) edge points in px
    lines: (K, 3) tag line (in cells) each point lies on
    H_init: starting homography (cells -> pixels); None starts from the svd fit
    max_iter: most Gauss-Newton steps to take
    tol: stop when a step changes the parameters by less than this (relative)
    dirs:
    bias_prior:

    returns (H, report): H normalized so H[2, 2] = 1.
    """
    # check that at least 2 vertical and 2 horizontal lines were passed
    _check_lines(lines)
    T = hartley_transform(points)
    scale = T[0, 0]  # normalized units per pixel
    p = _homogeneous(points) @ T.T

    # starting point: G' = G T^-1, since G p = G' p' = G' T p
    if H_init is None:
        G_norm = _svd_fit_normalized(p, lines)
    else:
        G_norm = np.linalg.inv(H_init) @ np.linalg.inv(T)
    G_norm = G_norm / G_norm[2, 2]

    b = 0.0
    w = np.sqrt(bias_prior * len(points))  # weight of the prior row

    def residuals(G: NDArray[float64], b: float) -> NDArray[float64]:
        if dirs is not None:
            return biased_residuals(G, p, lines, dirs, b)
        return perpendicular_residuals(G, p, lines)

    d = residuals(G_norm, b)
    cost = float(d @ d)
    rms = [np.sqrt(cost / len(d)) / scale]
    converged = False
    iterations = 0

    for iterations in range(1, max_iter + 1):
        # linearize: d(theta + delta) ~ d + J delta, and solve min |d + J delta| for delta.
        # the last column (G'[2, 2]) is dropped because that entry is fixed at 1
        J = jacobian(G_norm, p, lines)[:, :8]

        r = d  # residual vector
        if dirs is not None:
            # bias column: d(residual)/db = -polarity
            J = np.column_stack((J, -image_edge_normal_polarity(G_norm, lines, dirs)))  # pyright: ignore[reportConstantRedefinition]
            J = np.vstack((J, np.append(np.zeros(8), w)))  # pyright: ignore[reportConstantRedefinition]
            r = np.append(d, w * b)
        step = np.linalg.lstsq(J, -r, rcond=None)[0]

        # take the step, halving it while it makes the fit worse. starting from the linear fit
        # this almost never triggers; it is a safety net for poor starting points
        for _ in range(20):
            G_try = G_norm + np.append(step[:8], 0.0).reshape(3, 3)
            b_try = b + float(step[8]) if dirs is not None else 0.0
            d_try = residuals(G_try, b_try)
            cost_try = float(d_try @ d_try) + (w * b_try) ** 2
            if cost_try <= cost:
                break
            step = step / 2
        # if for loop completes (never breaks)
        else:
            converged = True  # no step improves the fit: already at the minimum
            break

        G_norm, b, d, cost = G_try, b_try, d_try, cost_try
        rms.append(np.sqrt(float(d @ d) / len(d)) / scale)
        if np.linalg.norm(step) < tol * (1.0 + np.linalg.norm(G_norm)):
            converged = True
            break

    H = np.linalg.inv(G_norm @ T)
    report = GaussNewtonReport(
        rms_px=tuple(rms), iterations=iterations, converged=converged, bias_px=b / scale
    )
    return H / H[2, 2], report


def all_edge_homography(img: Patch, tag_id: int, H_0: NDArray[float64]) -> NDArray[float64]:
    edges = tag_edges(tag_id)
    ep = measure_edge_points(img, edges, H_0)
    homography, _ = _fit_gauss_newton_homography(ep.points, ep.lines, H_init=H_0, dirs=ep.dirs)

    return homography


def main() -> None:

    from frc_vision.corner_homography import fit_corner_homography
    from frc_vision.profile import measure_edge_points
    from frc_vision.render import add_noise, compose_frame, make_H, project_all, render_tag
    from frc_vision.tag import generate_tag
    from frc_vision.tag_geometry import TAG_CORNERS_CELLS, C

    def corner_error(H: NDArray[float64], H_true: NDArray[float64]) -> float:
        """mean px distance between the outer corners under H and under the truth."""
        diff = project_all(H, TAG_CORNERS_CELLS) - project_all(H_true, TAG_CORNERS_CELLS)
        return float(np.linalg.norm(diff, axis=1).mean())

    def jacobian_check(G: NDArray[float64], p: NDArray[float64], lines: NDArray[float64]) -> float:
        """
        check hand derived jacobian correct (claude generated)
        """
        J = jacobian(G, p, lines)
        d = perpendicular_residuals(G, p, lines)
        worst = 0.0
        for idx in range(9):
            eps = 1e-7 * max(abs(G.flat[idx]), 1e-3)  # step scaled to the entry's size
            G_bumped = G.copy()
            G_bumped.flat[idx] += eps
            numeric = (perpendicular_residuals(G_bumped, p, lines) - d) / eps
            worst = max(worst, np.abs(J[:, idx] - numeric).max() / np.abs(numeric).max())
        return worst

    POSES = [
        ("frontal 1 m", (0, 0, 0), (0.0, 0.0, 1.0)),
        ("pitch 40 + yaw 60, 1 m", (0, 40, 60), (0.0, 0.0, 1.0)),
        ("frontal 5 m", (0, 0, 0), (0.0, 0.0, 5.0)),
    ]

    TAG_ID = 7
    IMG_NOISE = 1.0  # gray levels
    CORNER_NOISE = 0.1  # px per coordinate on the corners H0 is built from

    rng = np.random.default_rng(2791)
    edges = tag_edges(TAG_ID)
    cells = generate_tag(TAG_ID)

    for name, angles, t in POSES:
        H_m = make_H(*angles, t=np.array(t))  # meters, for the renderer
        H_true = H_m @ np.diag([C, C, 1.0])  # cells, for tag edges (l = (1,0,k) is in cells)
        H_true = H_true / H_true[2, 2]

        noisy_img = add_noise(compose_frame([render_tag(H_m, cells)]), sigma=IMG_NOISE, rng=rng)
        true_corners = project_all(H_true, TAG_CORNERS_CELLS)
        rough_corners = true_corners + rng.normal(0.0, CORNER_NOISE, (4, 2))

        H_0 = fit_corner_homography(noisy_img, rough_corners)
        ep = measure_edge_points(noisy_img, edges, H_0)

        print(
            f"--- {name}: {len(ep.points)} edge points, profile half-width {ep.half_width:.0f} px"
        )

        # svd fit
        H_lin = svd_homography(ep.points, ep.lines)
        p = _homogeneous(ep.points)
        d_lin = perpendicular_residuals(np.linalg.inv(H_lin), p, ep.lines)

        # check the hand-derived jacobian against finite differences
        rel = jacobian_check(np.linalg.inv(H_lin), p, ep.lines)
        print(f"  jacobian vs finite differences: max relative gap {rel:.1e}")

        # gauss-newton refinement, starting from the svd fit
        H_gn, report = _fit_gauss_newton_homography(ep.points, ep.lines)
        rms = ", ".join(f"{float(r):.4f}" for r in report.rms_px)
        print(f"  gauss-newton: {report.iterations} iterations, converged={report.converged}")
        print(f"    rms distance per iteration (px): {rms}")

        print("  corner error vs truth (px):")
        print(f"    H0 (4 noisy corners)  {corner_error(H_0, H_true):.4f}")
        print(
            f"    linear fit            {corner_error(H_lin, H_true):.4f}"
            f"   (rms {np.sqrt(np.mean(d_lin**2)):.4f} px)"
        )
        print(f"    gauss-newton          {corner_error(H_gn, H_true):.4f}")


if __name__ == "__main__":
    main()
