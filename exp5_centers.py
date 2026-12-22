"""实验五：用欧氏距离对比 K-medoids 与离散 K-center。"""
from itertools import combinations, cycle
from math import dist, isfinite

from plot_style import PURPLE, TEAL, figure, save_png


def pairwise(points, k):
    if not isinstance(k, int) or not 1 <= k <= len(points):
        raise ValueError("k 须为 1 到样本数之间的整数")
    if not points[0] or any(len(p) != len(points[0]) or not all(isfinite(v) for v in p)
                            for p in points):
        raise ValueError("样本须为同维的有限数值向量")
    return [[dist(a, b) for b in points] for a in points]


def assign(matrix, centers):
    """返回每个点的中心下标及距离。相同坐标的中心优先归属自身。"""
    owners = [i if i in centers else min(centers, key=row.__getitem__)
              for i, row in enumerate(matrix)]
    distances = [row[c] for row, c in zip(matrix, owners)]
    return owners, distances


def k_medoids(points, k):
    """前 k 个样本初始化，每轮采用使总距离下降最多的一次中心交换。"""
    matrix = pairwise(points, k)
    centers = list(range(k))
    while True:
        owners, distances = assign(matrix, centers)
        best_cost, best_centers = sum(distances), centers
        for pos in range(k):
            for candidate in range(len(points)):
                if candidate in centers:
                    continue
                trial = centers.copy()
                trial[pos] = candidate
                _, trial_distances = assign(matrix, trial)
                cost = sum(trial_distances)
                if cost < best_cost:
                    best_cost, best_centers = cost, trial
        if best_centers == centers:
            return centers, owners, sum(distances)
        centers = best_centers


def k_center(points, k):
    """枚举所有 k 个样本中心组合，求最小覆盖半径。适用于小数据集。"""
    matrix = pairwise(points, k)
    best_radius = float("inf")
    for centers in combinations(range(len(points)), k):
        owners, distances = assign(matrix, centers)
        radius = max(distances)
        if radius < best_radius:
            best_radius, best_centers, best_owners = radius, centers, owners
    return list(best_centers), best_owners, best_radius


def visualize(points, results):
    fig = figure(8.6, 5.1)
    axes = fig.subplots(len(results), 1, sharex=True, sharey=True, squeeze=False)
    for ax, (name, objective, centers, owners, score) in zip(axes[:, 0], results):
        ax.set_title(f"{name}   ·   {objective} {score:g}", fontsize=12)
        for c, color in zip(sorted(centers), cycle([PURPLE, TEAL, "#ca713b", "#47527f"])):
            members = [i for i, owner in enumerate(owners) if owner == c]
            for i in members:
                ax.plot([points[c][0], points[i][0]], [points[c][1], points[i][1]],
                        color=color, lw=2, alpha=.35, zorder=1)
                ax.annotate(f"P{i+1}", points[i], xytext=(0, 13), textcoords="offset points",
                            ha="center", color=color, fontsize=9)
            ax.scatter(*zip(*(points[i] for i in members)), s=64, color=color, zorder=2)
            ax.scatter(*points[c], s=235, marker="*", facecolor=color, edgecolor="#30274a",
                       linewidth=1, zorder=3)
        ax.set_ylabel("坐标 y")
        ax.margins(x=.08, y=.6)
        ax.locator_params(axis="y", nbins=3)
    axes[-1, 0].set_xlabel("坐标 x")
    return save_png(fig, "centers.png")


EXAMPLE = {
    "points": [(0, 0), (1, 0), (2, 0), (4, 0), (8, 0), (9, 0), (10, 0), (14, 0)],
    "k": 2,
}


def main(inputs=None):
    inputs = EXAMPLE if inputs is None else inputs
    points = inputs["points"]
    k = inputs["k"]
    if any(len(point) != 2 for point in points):
        raise ValueError("聚类可视化需要二维坐标")
    print("样本（从 P1 编号）：", points)
    print(f"中心个数 k = {k}，距离度量为欧氏距离")
    results = []
    for name, method, objective in [("K-medoids", k_medoids, "距离总和"),
                                    ("离散 K-center", k_center, "最大覆盖距离")]:
        centers, owners, score = method(points, k)
        results.append((name, objective, centers, owners, score))
        print(name)
        for c in sorted(centers):
            members = ", ".join(f"P{i+1}" for i, owner in enumerate(owners) if owner == c)
            print(f"  中心 P{c+1} {points[c]}，簇成员：{members}")
        print(f"  {objective} = {score:.2f}")
    return visualize(points, results), {"样本数": len(points), "中心数": len(results[0][2]),
        "K-medoids 距离总和": f"{results[0][-1]:g}", "K-center 覆盖半径": f"{results[1][-1]:g}"}


if __name__ == "__main__":
    main()
