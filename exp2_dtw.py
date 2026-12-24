"""实验二：动态时间规整，局部代价为绝对差。"""
from math import inf, isfinite  # 导入工具

from plot_style import PURPLE, SCALE, TEAL, figure, save_png  # 导入工具

def dtw(x, y):  # 返回 DTW 距离、代价表和路径
    n, m = len(x), len(y)  # 读取序列长度
    if not n or not m or not all(isfinite(v) for seq in (x, y) for v in seq):  # 检查非空且数值有限
        raise ValueError("请输入两个非空的有限数值序列")  # 提示输入错误
    cost = [[inf] * (m + 1) for _ in range(n + 1)]  # 无穷边界阻止路径越界进入
    cost[0][0] = 0  # 空序列的起点代价为 0
    for i, a in enumerate(x, 1):  # 表格从第 1 行开始
        for j, b in enumerate(y, 1):  # 遍历 Y 的各个值
            previous = min(cost[i-1][j-1], cost[i-1][j], cost[i][j-1])  # 取左上、上、左的最小累计代价
            cost[i][j] = previous + abs(a - b)  # 加上当前两数的绝对差

    i, j = n, m  # 从右下角回溯
    path = []  # 保存对齐下标
    while i and j:  # 直到抵达边界
        path.append((i - 1, j - 1))  # 记录本次配对
        i, j = min(((i-1, j-1), (i-1, j), (i, j-1)), key=lambda p: cost[p[0]][p[1]])  # 沿最小代价前驱回溯；并列优先左上
    return cost[n][m], [row[1:] for row in cost[1:]], path[::-1]  # 去掉辅助边界，反转回溯路径

def visualize(x, y, matrix, path):  # 绘图
    fig = figure(9, 4.4)  # 建图
    seq, grid = fig.subplots(1, 2)  # 画图时把画布分两栏
    seq.plot(range(len(x)), x, "o-", color=PURPLE, label="序列 X", lw=2)  # 画 X 的原始序列
    seq.plot(range(len(y)), y, "s--", color=TEAL, label="序列 Y", lw=2)  # 画 Y 的原始序列
    seq.set(title="输入序列", xlabel="序列下标", ylabel="取值")  # 标出序列坐标
    seq.set_xticks(range(max(len(x), len(y))))  # 横轴覆盖较长序列
    seq.grid(axis="y", color="#e9e4f0")  # 添加水平参考线
    seq.legend(frameon=False)  # 显示图例
    grid.imshow(matrix, cmap=SCALE, alpha=.65)  # 累计代价热力图
    rows, cols = zip(*path)  # 分离路径行列
    grid.plot(cols, rows, color="#e36d28", lw=3.5, marker="o", markersize=14)  # 叠加最优路径
    for i, row in enumerate(matrix):  # 遍历代价矩阵各行
        for j, value in enumerate(row):  # 遍历当前行的列
            grid.text(j, i, f"{value:g}", ha="center", va="center", color="#211532")  # 标注累计代价
    grid.set(title="累计代价与最优路径", xlabel="Y 下标", ylabel="X 下标")  # 设置图形
    grid.set(xticks=range(len(y)), yticks=range(len(x)))  # 按原序列下标标注
    return save_png(fig, "dtw.png")  # 保存 PNG

EXAMPLE = {"x": [1, 2, 3, 2], "y": [1, 1, 2, 4, 2]}  # 示例数据

def main(inputs=None):  # 实验入口
    inputs = EXAMPLE if inputs is None else inputs  # 选择输入
    x, y = inputs["x"], inputs["y"]  # 读取两条序列
    distance, matrix, path = dtw(x, y)  # 真正调用算法
    print(f"X = {x}\nY = {y}\n累计代价矩阵（行对应 X，列对应 Y）")  # 输出结果
    for row in matrix:  # 逐行读取代价表
        print(" ".join(f"{v:3}" for v in row))  # 输出结果
    print("最优路径（从 0 编号）：", path)  # 输出结果
    print("DTW 距离：", distance)  # 输出结果
    return visualize(x, y, matrix, path), {  # 返回图和指标
        "DTW 距离": distance, "X / Y 长度": f"{len(x)} / {len(y)}",  # 数据或指标
        "最优路径点数": len(path)}  # 数据或指标

if __name__ == "__main__":  # 直接运行入口
    main()  # 运行实验
