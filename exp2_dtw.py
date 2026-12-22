"""实验二：动态时间规整，局部代价为绝对差。"""
from math import inf, isfinite

from plot_style import PURPLE, SCALE, TEAL, figure, save_png


def dtw(x, y):
    """返回 DTW 累计距离、累计代价矩阵和最优路径（下标从 0 开始）。"""
    n, m = len(x), len(y)
    if not n or not m or not all(isfinite(v) for seq in (x, y) for v in seq):
        raise ValueError("请输入两个非空的有限数值序列")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = abs(x[i-1] - y[j-1]) + min(
                cost[i-1][j-1], cost[i-1][j], cost[i][j-1])

    i, j = n, m
    path = []
    while i and j:
        path.append((i - 1, j - 1))
        # 并列时依次优先对角线、上方、左方，保证结果可复现。
        i, j = min(((i-1, j-1), (i-1, j), (i, j-1)), key=lambda p: cost[p[0]][p[1]])
    return cost[n][m], [row[1:] for row in cost[1:]], path[::-1]


def visualize(x, y, matrix, path):
    fig = figure(9, 4.4)
    seq, grid = fig.subplots(1, 2)
    # 左侧在各自序列的索引位置画点；右侧在累计代价格上叠加真实回溯路径。
    seq.plot(range(len(x)), x, "o-", color=PURPLE, label="序列 X", lw=2)
    seq.plot(range(len(y)), y, "s--", color=TEAL, label="序列 Y", lw=2)
    seq.set(title="输入序列", xlabel="序列下标", ylabel="取值")
    seq.set_xticks(range(max(len(x), len(y))))
    seq.grid(axis="y", color="#e9e4f0")
    seq.legend(frameon=False)
    grid.imshow(matrix, cmap=SCALE, alpha=.65)
    grid.plot([j for i, j in path], [i for i, j in path], color="#e36d28",
              lw=3.5, marker="o", markersize=14)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            grid.text(j, i, f"{value:g}", ha="center", va="center", color="#211532")
    grid.set(title="累计代价与最优路径", xlabel="Y 下标", ylabel="X 下标")
    grid.set_xticks(range(len(y)))
    grid.set_yticks(range(len(x)))
    return save_png(fig, "dtw.png")


EXAMPLE = {
    "x": [1, 2, 3, 2],
    "y": [1, 1, 2, 4, 2],
}


def main(inputs=None):
    inputs = EXAMPLE if inputs is None else inputs
    x = inputs["x"]
    y = inputs["y"]
    distance, matrix, path = dtw(x, y)
    print(f"X = {x}\nY = {y}\n累计代价矩阵（行对应 X，列对应 Y）")
    for row in matrix:
        print(" ".join(f"{v:3}" for v in row))
    print("最优路径（从 0 编号）：", path)
    print("DTW 距离：", distance)
    return visualize(x, y, matrix, path), {
        "DTW 距离": distance, "X / Y 长度": f"{len(x)} / {len(y)}",
        "最优路径点数": len(path)}


if __name__ == "__main__":
    main()
