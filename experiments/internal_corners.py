import numpy as np
from matplotlib import pyplot as plt
from numpy import float64, int_
from numpy.typing import NDArray

from frc_vision.corner_homography import dlt, make_H, project_all
from frc_vision.render import compose_frame, render_tag
from frc_vision.tag import generate_tag, tag_corner_matrix
from frc_vision.tag_geometry import LATTICE, OUTER_CORNER_IDX, TAG_CORNERS_M

# true corners
H_true = make_H(30, 5, 1)
true = project_all(H_true, TAG_CORNERS_M)


def corner_rmse(idx: NDArray[np.intp], T: int = 1000) -> float:
    tag_pts = LATTICE[idx]

    # generate the same random noise for every tag
    rng = np.random.default_rng(2791)
    noise = rng.normal(0.0, 0.1, size=(T, 81, 2))[:, idx, :]
    noisy_img = project_all(H_true, tag_pts) + noise

    errors = []
    for img in noisy_img:
        H_est = dlt(tag_pts, img)

        est = project_all(H_est, TAG_CORNERS_M)

        d2 = ((est - true) ** 2).sum(axis=1)
        rmse = np.sqrt(d2.mean())

        errors.append(rmse)

    return float(np.sqrt(np.mean(np.square(errors))))


def sweep_tags(tag_ids: list[int], T: int = 1000) -> tuple[NDArray[int_], NDArray[float64]]:
    counts = np.array([int(tag_corner_matrix(i).sum()) for i in tag_ids])
    rmses = np.array([corner_rmse(np.flatnonzero(tag_corner_matrix(i)), T) for i in tag_ids])
    return counts, rmses


def plot_sweep(counts: NDArray[int_], rmses: NDArray[float64], tag_ids: list[int]) -> None:
    plt.scatter(counts, rmses, s=10)
    for i, n, r in zip(tag_ids, counts, rmses, strict=True):
        plt.annotate(str(i), (n, r), fontsize=7, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("corners on tag")
    plt.ylabel("outer-corner RMSE (px)")
    plt.show()


def sweep_summary(
    tag_ids: list[int], counts: NDArray[int_], rmses: NDArray[float64], base: float, top: int = 5
) -> str:
    ids = np.asarray(tag_ids)
    ratio = rmses / base
    order = np.argsort(rmses)  # best (lowest RMSE) first
    r = np.corrcoef(counts, rmses)[0, 1]

    lines = [
        f"Tags tested: {len(ids)}    4-corner baseline: {base:.4f} px",
        "",
        f"{'':<10} {'RMSE (px)':>10} {'vs 4-corner':>12} {'corners':>8}",
        "-" * 43,
    ]
    for label, i in [("best", order[0]), ("median", order[len(order) // 2]), ("worst", order[-1])]:
        lines.append(f"{label:<10} {rmses[i]:>10.4f} {ratio[i]:>12.0%} {counts[i]:>8}")

    lines += [
        "",
        f"corners per tag: {counts.min()}-{counts.max()}    corr(corners, RMSE) = {r:+.2f}",
        "",
        f"{'rank':<6} {'tag':>5} {'corners':>8} {'RMSE (px)':>10} {'vs 4-corner':>12}",
        "-" * 45,
    ]
    # top and bottom `top` tags; everything if the list is short
    shown = [*list(order[:top]), None, *list(order[-top:])] if len(order) > 2 * top else list(order)
    for k in shown:
        if k is None:
            lines.append("...")
            continue
        rank = int(np.where(order == k)[0][0]) + 1
        lines.append(f"{rank:<6} {ids[k]:>5} {counts[k]:>8} {rmses[k]:>10.4f} {ratio[k]:>12.0%}")

    return "\n".join(lines)


def all_tag_test(plot: bool = False, T: int = 1000) -> str:
    tag_ids = list(range(1, 33))
    counts, rmses = sweep_tags(tag_ids, T)
    base = corner_rmse(OUTER_CORNER_IDX, T)

    if plot:
        plot_sweep(counts, rmses, tag_ids)

    return sweep_summary(tag_ids, counts, rmses, base)


def plot_noisy_tag() -> None:
    TAG_ID, SIGMA = 7, 0.1
    H_true = make_H(
        0, 5, 35, t=np.array([0, 0, 0.5])
    )  # same pose as internal_corners (meters -> px)
    frame = compose_frame([render_tag(H_true, generate_tag(TAG_ID))])

    # one draw of the same noise internal_corners uses, in px
    idx = np.flatnonzero(tag_corner_matrix(TAG_ID))
    rng = np.random.default_rng(2791)
    noisy = project_all(H_true, LATTICE[idx]) + rng.normal(0.0, SIGMA, size=(81, 2))[idx]

    # the renderer centers pixel (u, v) at (u, v), which is imshow's default
    plt.imshow(frame.pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    plt.scatter(noisy[:, 0], noisy[:, 1], s=8, c="red")

    # crop to the tag plus a 20 px margin (y axis flipped so +v points down)
    outer = project_all(H_true, TAG_CORNERS_M)
    center = (outer.max(axis=0) + outer.min(axis=0)) / 2
    half = (outer.max(axis=0) - outer.min(axis=0)).max() / 2 + 20  # 20 px margin
    plt.xlim(center[0] - half, center[0] + half)
    plt.ylim(center[1] + half, center[1] - half)  # flipped so +v points down
    plt.title(rf"corner noise  $\sigma$ = {SIGMA} px")
    plt.show()


def main() -> None:
    tag_id = 7
    corner_matrix = tag_corner_matrix(tag_id)

    tests = [
        ("4 outer corners", OUTER_CORNER_IDX),
        (f"tag {tag_id} corners", np.flatnonzero(corner_matrix)),
    ]

    print(f"{'point set':<20} {'N':>4} {'RMSE (px)':>10} {'vs 4-corner':>12}")
    print("-" * 49)
    base = None
    for name, pts in tests:
        rmse = corner_rmse(pts)
        base = base or rmse
        print(f"{name:<20} {len(pts):>4} {rmse:>10.4f} {rmse / base:>11.0%}")

    print()
    print(all_tag_test())

    plot_noisy_tag()


if __name__ == "__main__":
    main()
