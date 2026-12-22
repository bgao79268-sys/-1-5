"""实验二：动态时间规整，局部代价为绝对差。"""  # 模块说明和数学工具。inf 表示正无穷，isfinite 检查输入是否有限。  # 模块说明，概括本实验的目标和算法。
from math import inf, isfinite  # 模块说明和数学工具。inf 表示正无穷，isfinite 检查输入是否有限。

from plot_style import PURPLE, SCALE, TEAL, figure, save_png  # 导入绘图颜色、画布和保存图片的函数。


def dtw(x, y):  # 定义 DTW 函数，返回距离、累计代价表、对齐路径三项结果。
    """返回 DTW 累计距离、累计代价矩阵和最优路径（下标从 0 开始）。"""  # 定义 DTW 函数，返回距离、累计代价表、对齐路径三项结果。  # 函数说明结束，说明文字供阅读和查阅。
    n, m = len(x), len(y)  # n 和 m 分别是两条序列的长度，允许不一样长。
    if not n or not m or not all(isfinite(v) for seq in (x, y) for v in seq):  # 检查序列是否为空、是否含无穷或 NaN，避免计算无意义的路径。
        raise ValueError("请输入两个非空的有限数值序列")  # 检查序列是否为空、是否含无穷或 NaN，避免计算无意义的路径。
    cost = [[inf] * (m + 1) for _ in range(n + 1)]  # 建立多一行、多一列的表，先填无穷大，防止路径从错误的边界进入。
    cost[0][0] = 0  # 还没有配对任何元素时，起点总代价为零。
    for i in range(1, n + 1):  # 用 i、j 逐行逐列填表，从 1 开始，因为第 0 行和第 0 列留给边界。
        for j in range(1, m + 1):  # 用 i、j 逐行逐列填表，从 1 开始，因为第 0 行和第 0 列留给边界。
            cost[i][j] = abs(x[i-1] - y[j-1]) + min(  # abs 算当前两个元素的绝对差，再加上最便宜的前驱代价。表从 1 开始，序列下标从 0 开始，所以用 i−1、j−1。
                cost[i-1][j-1], cost[i-1][j], cost[i][j-1])  # 三个候选分别来自左上、上、左。左上表示两条序列一起前进，上或左允许一边的元素重复参与对齐。

    i, j = n, m  # 从表的右下角开始回溯，先建空列表保存路径。
    path = []  # 从表的右下角开始回溯，先建空列表保存路径。
    while i and j:  # 还在有效区域内，就把当前位置转换成原序列下标，并加入路径。
        path.append((i - 1, j - 1))  # 还在有效区域内，就把当前位置转换成原序列下标，并加入路径。
        # 并列时依次优先对角线、上方、左方，保证结果可复现。
        i, j = min(((i-1, j-1), (i-1, j), (i, j-1)), key=lambda p: cost[p[0]][p[1]])  # min 比较三个前驱坐标，key 告诉它按格内累计代价选。返回的是坐标，因此可以继续往前走。
    return cost[n][m], [row[1:] for row in cost[1:]], path[::-1]  # 返回右下角总距离、去掉辅助边界的表，以及反转后的正向路径。


def visualize(x, y, matrix, path):  # 画图时把画布分两栏，左边画原始序列，右边画累计代价。
    fig = figure(9, 4.4)  # 画图时把画布分两栏，左边画原始序列，右边画累计代价。
    seq, grid = fig.subplots(1, 2)  # 画图时把画布分两栏，左边画原始序列，右边画累计代价。
    # 左侧在各自序列的索引位置画点；右侧在累计代价格上叠加真实回溯路径。
    seq.plot(range(len(x)), x, "o-", color=PURPLE, label="序列 X", lw=2)  # 横坐标取序列下标，纵坐标取原值，用不同颜色、点形和线型区分 X 和 Y。
    seq.plot(range(len(y)), y, "s--", color=TEAL, label="序列 Y", lw=2)  # 横坐标取序列下标，纵坐标取原值，用不同颜色、点形和线型区分 X 和 Y。
    seq.set(title="输入序列", xlabel="序列下标", ylabel="取值")  # 设置标题、坐标、网格和图例；横轴覆盖较长的序列。
    seq.set_xticks(range(max(len(x), len(y))))  # 设置标题、坐标、网格和图例；横轴覆盖较长的序列。
    seq.grid(axis="y", color="#e9e4f0")  # 设置标题、坐标、网格和图例；横轴覆盖较长的序列。
    seq.legend(frameon=False)  # 设置标题、坐标、网格和图例；横轴覆盖较长的序列。
    grid.imshow(matrix, cmap=SCALE, alpha=.65)  # 把累计代价表画成带透明度的热力图。
    grid.plot([j for i, j in path], [i for i, j in path], color="#e36d28",  # 用 path 画橙色折线。表格下标是行 i、列 j，画图时横坐标先放 j，纵坐标放 i。
              lw=3.5, marker="o", markersize=14)  # 用 path 画橙色折线。表格下标是行 i、列 j，画图时横坐标先放 j，纵坐标放 i。
    for i, row in enumerate(matrix):  # 遍历表格，把真实累计代价写在每个格子中心。
        for j, value in enumerate(row):  # 遍历表格，把真实累计代价写在每个格子中心。
            grid.text(j, i, f"{value:g}", ha="center", va="center", color="#211532")  # 遍历表格，把真实累计代价写在每个格子中心。
    grid.set(title="累计代价与最优路径", xlabel="Y 下标", ylabel="X 下标")  # 标清楚列对应 Y，行对应 X，两边分别使用各自的下标。
    grid.set_xticks(range(len(y)))  # 标清楚列对应 Y，行对应 X，两边分别使用各自的下标。
    grid.set_yticks(range(len(x)))  # 标清楚列对应 Y，行对应 X，两边分别使用各自的下标。
    return save_png(fig, "dtw.png")  # 导出 dtw.png 并返回文件路径。


EXAMPLE = {  # 给出默认的 X、Y 两条序列。
    "x": [1, 2, 3, 2],  # 给出默认的 X、Y 两条序列。
    "y": [1, 1, 2, 4, 2],  # 给出默认的 X、Y 两条序列。
}  # 给出默认的 X、Y 两条序列。


def main(inputs=None):  # 选择网页输入或默认数据，取出 X、Y。
    inputs = EXAMPLE if inputs is None else inputs  # 选择网页输入或默认数据，取出 X、Y。
    x = inputs["x"]  # 选择网页输入或默认数据，取出 X、Y。
    y = inputs["y"]  # 选择网页输入或默认数据，取出 X、Y。
    distance, matrix, path = dtw(x, y)  # 真正调用算法，一次接收距离、矩阵和路径。
    print(f"X = {x}\nY = {y}\n累计代价矩阵（行对应 X，列对应 Y）")  # 打印两条原序列，再按行输出累计代价表。
    for row in matrix:  # 打印两条原序列，再按行输出累计代价表。
        print(" ".join(f"{v:3}" for v in row))  # 打印两条原序列，再按行输出累计代价表。
    print("最优路径（从 0 编号）：", path)  # 输出最优配对的下标序列及最终总代价。
    print("DTW 距离：", distance)  # 输出最优配对的下标序列及最终总代价。
    return visualize(x, y, matrix, path), {  # 把本次算出的矩阵和路径交给绘图函数，同时返回距离、长度和路径点数。
        "DTW 距离": distance, "X / Y 长度": f"{len(x)} / {len(y)}",  # 把本次算出的矩阵和路径交给绘图函数，同时返回距离、长度和路径点数。
        "最优路径点数": len(path)}  # 把本次算出的矩阵和路径交给绘图函数，同时返回距离、长度和路径点数。


if __name__ == "__main__":  # 直接运行脚本时，从 main 开始执行。
    main()  # 直接运行脚本时，从 main 开始执行。
