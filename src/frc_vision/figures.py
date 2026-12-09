"""
figures for slides. plotting code depends on everything (renderer, geometry, detector),
so it lives here instead of in the detector modules.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import NDArray

from frc_vision.corner_homography import make_H, project_all
from frc_vision.edge_profiles import edge_profiles, find_edge_points
from frc_vision.least_squares import fit_sides, intersect_sides
from frc_vision.render import Patch, add_noise, compose_frame, render_tag
from frc_vision.tag import generate_tag
from frc_vision.tag_geometry import C, S


def plot_profiles(ax_img: Axes, ax_prof: Axes, zoom: float = 0.5, n_show: int = 5) -> None:
    """
    left: brightness profiles on the image, zoomed toward the top-left corner.
    right: brightness along the first n_show profiles of the top side, with the half level
    (where each edge point is placed) as a dotted line.

    zoom: fraction of the full tag view to keep, shrunk toward the top-left corner (0.5 = 2x)
    n_show: how many profiles of the top side to plot on the right (highlighted on the left)
    """
    rng = np.random.default_rng(2791)
    H_true = make_H(30, 5, 1)
    frame = compose_frame([render_tag(H_true, generate_tag(7))])
    noisy = add_noise(frame, sigma=1.0, rng=rng)

    border = np.array([(-S, -S), (S, -S), (S, S), (-S, S)])
    true_corners = project_all(H_true, border)
    corners = true_corners + rng.normal(0.0, 1.0, size=(4, 2))

    samples, profiles, s = edge_profiles(noisy, corners)
    points, valid = find_edge_points(samples, profiles)
    colors = [f"C{i}" for i in range(n_show)]

    # ---- left: the image, zoomed toward the top-left corner ----
    starts = samples[:, :, 0, :].reshape(-1, 2)
    ends = samples[:, :, -1, :].reshape(-1, 2)
    ax_img.imshow(noisy.pixels, cmap="gray", vmin=0, vmax=255)
    ax_img.plot([starts[:, 0], ends[:, 0]], [starts[:, 1], ends[:, 1]], c="orange", lw=0.8)
    for i, c in enumerate(colors):  # the profiles plotted on the right, in matching colors
        seg = samples[0, i]
        ax_img.plot(seg[[0, -1], 0], seg[[0, -1], 1], c=c, lw=2)
    ax_img.scatter(points[valid][:, 0], points[valid][:, 1], s=8, c="lime", zorder=3)

    # full view: the tag plus a 20 px margin. then shrink it toward the corner by `zoom`:
    # each limit moves to corner + zoom * (limit - corner), so the corner stays put on screen
    pad = 20
    x_full = np.array([true_corners[:, 0].min() - pad, true_corners[:, 0].max() + pad])
    y_full = np.array([true_corners[:, 1].max() + pad, true_corners[:, 1].min() - pad])
    cu, cv = true_corners[0]
    ax_img.set_xlim(cu + zoom * (x_full - cu))
    ax_img.set_ylim(cv + zoom * (y_full - cv))
    ax_img.set_aspect("equal")
    ax_img.set_title("brightness profiles across each edge")

    # ---- right: brightness along the highlighted profiles ----
    for i, c in enumerate(colors):
        ax_prof.plot(s, profiles[0, i], c=c)
    # half level: halfway between the light and dark ends (first and last 4 samples), as in
    # find_edge_points. averaged over the shown profiles, since they're almost identical
    half = (profiles[0, :n_show, :4].mean() + profiles[0, :n_show, -4:].mean()) / 2
    ax_prof.axhline(half, ls=":", c="black", lw=1, label="half level")
    # where each profile crosses it = where its edge point goes
    centre = samples[0, :n_show, len(s) // 2]  # s = 0 on each profile
    normal = samples[0, 0, -1] - samples[0, 0, 0]
    normal /= np.linalg.norm(normal)
    offsets = (points[0, :n_show] - centre) @ normal
    ax_prof.scatter(offsets, np.full(n_show, half), c=colors, s=25, zorder=3, label="edge points")
    ax_prof.legend(fontsize=8)
    ax_prof.set_title(f"brightness across the edge (first {n_show} profiles)")
    ax_prof.set_xlabel("offset along inward normal (px)")
    ax_prof.set_ylabel("brightness")


def plot_side_fits(ax_img: Axes, ax_zoom: Axes, corner: int = 0, r: float = 4.0) -> None:
    """
    left: edge points (colored by side) and the four fitted lines on the image.
    right: one corner zoomed to +-r px, comparing the rough, true and fitted corners.

    corner: which corner to zoom on (0 = top-left, clockwise)
    r: half-width of the zoomed view, px
    """
    rng = np.random.default_rng(2791)
    H_true = make_H(30, 5, 1)
    noisy = add_noise(compose_frame([render_tag(H_true, generate_tag(7))]), sigma=1.0, rng=rng)

    border = np.array([(-S, -S), (S, -S), (S, S), (-S, S)])
    true_corners = project_all(H_true, border)
    rough = true_corners + rng.normal(0.0, 1.0, size=(4, 2))

    samples, profiles, _ = edge_profiles(noisy, rough)
    points, valid = find_edge_points(samples, profiles)
    lines, used, _ = fit_sides(points, valid)
    fitted = intersect_sides(lines)
    err = np.linalg.norm(fitted - true_corners, axis=1)
    colors = ["tab:red", "tab:green", "tab:cyan", "tab:purple"]

    # ---- left: edge points and fitted lines ----
    pad = 20
    ax_img.imshow(noisy.pixels, cmap="gray", vmin=0, vmax=255)
    closed = np.vstack((fitted, fitted[:1]))
    ax_img.plot(closed[:, 0], closed[:, 1], c="yellow", lw=0.8, label="fitted lines")
    for k in range(4):
        ax_img.scatter(points[k][used[k], 0], points[k][used[k], 1], s=8, c=colors[k])
    ax_img.scatter(fitted[:, 0], fitted[:, 1], s=30, marker="x", c="yellow", label="fitted corners")
    ax_img.set_xlim(true_corners[:, 0].min() - pad, true_corners[:, 0].max() + pad)
    ax_img.set_ylim(true_corners[:, 1].max() + pad, true_corners[:, 1].min() - pad)
    ax_img.set_aspect("equal")
    ax_img.legend(loc="lower right", fontsize=8)
    ax_img.set_title("edge points (color = side) and fitted lines")

    # ---- right: one corner, zoomed ----
    k = corner
    cu, cv = true_corners[k]
    ax_zoom.imshow(noisy.pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for side in (k - 1, k):  # the two sides that meet at corner k
        a, b, c = lines[side]
        if abs(b) > abs(a):  # more horizontal: solve for v
            uu = np.array([cu - r, cu + r])
            ax_zoom.plot(uu, -(a * uu + c) / b, c=colors[side], lw=1)
        else:  # more vertical: solve for u
            vv = np.array([cv - r, cv + r])
            ax_zoom.plot(-(b * vv + c) / a, vv, c=colors[side], lw=1)
    ax_zoom.scatter(*rough[k], s=60, marker="x", c="red", label="rough")
    ax_zoom.scatter(*true_corners[k], s=80, marker="+", c="blue", label="true")
    ax_zoom.scatter(*fitted[k], s=60, marker="x", c="yellow", label=f"fitted ({err[k]:.3f} px off)")
    ax_zoom.set_xlim(cu - r, cu + r)
    ax_zoom.set_ylim(cv + r, cv - r)
    ax_zoom.set_aspect("equal")
    ax_zoom.legend(loc="lower right", fontsize=8)
    ax_zoom.set_title(f"corner {k}, zoomed to ±{r:g} px")


def _render_scene(seed: int) -> tuple[NDArray[np.float64], Patch, NDArray[np.float64]]:
    """tag 7 at 0.5 m, yawed 35 degrees, with sensor noise. returns (H_true, frame, corners px)."""
    H_true = make_H(roll_deg=0, pitch_deg=0, yaw_deg=35, t=np.array([0, 0, 0.5]))  # meters -> px
    frame = compose_frame([render_tag(H_true, generate_tag(7), F=16)])
    noisy = add_noise(frame, sigma=1.0, rng=np.random.default_rng(seed))
    border = np.array([(-S, -S), (S, -S), (S, S), (-S, S)])  # outer corners, meters
    return H_true, noisy, project_all(H_true, border)


def plot_render(ax: Axes | None = None, seed: int = 2791, full_frame: bool = False) -> None:
    """
    draws the rendered, noisy tag with its outer corners in red, cropped to the tag.

    ax: axes to draw into; None uses the current axes. the caller shows or saves the figure.
    seed: noise seed, so the image is the same on every run
    full_frame: show the whole camera image instead of cropping to the tag
    """
    ax = ax or plt.gca()
    _, noisy, corners = _render_scene(seed)

    # the renderer centers pixel (u, v) at (u, v), which is imshow's default
    ax.imshow(noisy.pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.scatter(corners[:, 0], corners[:, 1], s=8, c="red")

    if not full_frame:
        pad = 20  # px around the tag
        ax.set_xlim(corners[:, 0].min() - pad, corners[:, 0].max() + pad)
        ax.set_ylim(corners[:, 1].max() + pad, corners[:, 1].min() - pad)  # flipped: +v down
    ax.set_aspect("equal")
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    ax.set_title("rendered tag")


def _draw_axes(
    ax: Axes,
    origin: NDArray[np.float64],
    x_tip: NDArray[np.float64],
    y_tip: NDArray[np.float64],
    labels: tuple[str, str],
) -> None:
    """red arrow to x_tip, green arrow to y_tip, blue origin dot, labels at the tips."""

    o = (float(origin[0]), float(origin[1]))
    xt = (float(x_tip[0]), float(x_tip[1]))
    yt = (float(y_tip[0]), float(y_tip[1]))

    arrow = {"arrowstyle": "-|>", "lw": 2, "mutation_scale": 15}
    ax.annotate("", xy=xt, xytext=o, arrowprops={**arrow, "color": "red"})
    ax.annotate("", xy=yt, xytext=o, arrowprops={**arrow, "color": "limegreen"})
    ax.annotate(
        labels[0],
        xt,
        xytext=(6, 0),
        textcoords="offset points",
        color="red",
        fontsize=13,
        fontweight="bold",
        va="center",
    )
    ax.annotate(
        labels[1],
        yt,
        xytext=(0, -6),
        textcoords="offset points",
        color="limegreen",
        fontsize=13,
        fontweight="bold",
        ha="center",
        va="top",
    )
    ax.scatter(*origin, s=40, c="blue", zorder=4)


def plot_render_with_axes(
    ax: Axes | None = None, seed: int = 2791, full_frame: bool = False
) -> None:
    """
    plot_render plus two sets of axes:
    - the tag's X and Y, drawn where the camera sees them: points on the tag projected with H
    - the image's own u (right) and v (down), from the image center (full_frame only)

    the image axes are 30% of the image width, so on a slide they look as long as the 3-cell
    axes in plot_tag_with_axes (3 of its 10 cells) when both panels are the same size.
    """
    ax = ax or plt.gca()
    plot_render(ax, seed, full_frame)
    H_true, frame, _ = _render_scene(seed)

    # tag axes: origin and 3-cell tips on the tag (meters), projected into the image
    origin, x_tip, y_tip = project_all(H_true, np.array([(0, 0), (3 * C, 0), (0, 3 * C)]))
    _draw_axes(ax, origin, x_tip, y_tip, ("X", "Y"))

    if full_frame:
        w = frame.pixels.shape[1]
        length = 0.3 * w
        origin = np.array([0.0, 0.0])  # pixel coordinates start at the top-left pixel
        right = np.array([length, 0.0])
        down = np.array([0.0, length])
        _draw_axes(ax, origin, origin + right, origin + down, ("u", "v"))

        h = frame.pixels.shape[0]
        ax.set_xlim(-40, w)  # a little room left of the image for the origin dot
        ax.set_ylim(h, -40)  # flipped: +v down; room above the image for the u label

    ax.set_title("Tag Projected Into Image Coordinate System (u, v)")
