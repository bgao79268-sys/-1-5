"""实验五：用欧氏距离对比 K-medoids 与离散 K-center。"""  # 导入枚举组合、循环使用配色、计算欧氏距离和检查数值的工具，以及公共绘图方法。  # 模块说明，概括本实验的目标和算法。
from itertools import combinations, cycle  # 导入枚举组合、循环使用配色、计算欧氏距离和检查数值的工具，以及公共绘图方法。
from math import dist, isfinite  # 导入枚举组合、循环使用配色、计算欧氏距离和检查数值的工具，以及公共绘图方法。

from plot_style import PURPLE, TEAL, figure, save_png  # 导入枚举组合、循环使用配色、计算欧氏距离和检查数值的工具，以及公共绘图方法。


def pairwise(points, k):  # 准备计算样本间距离。先检查 k 是整数，至少为 1，且不超过样本数。
    if not isinstance(k, int) or not 1 <= k <= len(points):  # 准备计算样本间距离。先检查 k 是整数，至少为 1，且不超过样本数。
        raise ValueError("k 须为 1 到样本数之间的整数")  # 准备计算样本间距离。先检查 k 是整数，至少为 1，且不超过样本数。
    if not points[0] or any(len(p) != len(points[0]) or not all(isfinite(v) for v in p)  # 对所有样本检查维数一致、坐标非空且数值有限，否则报告输入错误。
                            for p in points):  # 对所有样本检查维数一致、坐标非空且数值有限，否则报告输入错误。
        raise ValueError("样本须为同维的有限数值向量")  # 对所有样本检查维数一致、坐标非空且数值有限，否则报告输入错误。
    return [[dist(a, b) for b in points] for a in points]  # 内层循环算一个点 a 到每个点 b 的欧氏距离，外层换起点 a，最终得到方阵。例如 (0,0) 到 (3,4) 的距离为 5。


def assign(matrix, centers):  # 这个函数负责在中心已选定时，把每个样本分给最近的中心，并返回距离。
    """返回每个点的中心下标及距离。相同坐标的中心优先归属自身。"""  # 这个函数负责在中心已选定时，把每个样本分给最近的中心，并返回距离。  # 函数说明结束，说明文字供阅读和查阅。
    owners = [i if i in centers else min(centers, key=row.__getitem__)  # 如果样本自己是中心，归自己；否则比较候选中心 c 对应的 row[c]，取距离最小的中心下标。
              for i, row in enumerate(matrix)]  # enumerate 逐个给出样本编号 i 和它到全部点的距离行 row，供上一行选择中心。
    distances = [row[c] for row, c in zip(matrix, owners)]  # 将每行距离表与已经选好的中心编号配对，用 row[c] 取该样本到所属中心的距离。
    return owners, distances  # 返回两张对应列表：每个点归谁、到它有多远。


def k_medoids(points, k):  # K-medoids 先计算距离表，并选编号 0 到 k−1 的样本当初始中心。
    """前 k 个样本初始化，每轮采用使总距离下降最多的一次中心交换。"""  # K-medoids 先计算距离表，并选编号 0 到 k−1 的样本当初始中心。  # 函数说明结束，说明文字供阅读和查阅。
    matrix = pairwise(points, k)  # K-medoids 先计算距离表，并选编号 0 到 k−1 的样本当初始中心。
    centers = list(range(k))  # K-medoids 先计算距离表，并选编号 0 到 k−1 的样本当初始中心。
    while True:  # 重复尝试交换。先按现有中心分组，算出总距离，作为本轮需要改进的基准。
        owners, distances = assign(matrix, centers)  # 重复尝试交换。先按现有中心分组，算出总距离，作为本轮需要改进的基准。
        best_cost, best_centers = sum(distances), centers  # 重复尝试交换。先按现有中心分组，算出总距离，作为本轮需要改进的基准。
        for pos in range(k):  # 逐个尝试替换每个中心位置；遍历所有样本，已经是中心的候选就跳过。
            for candidate in range(len(points)):  # 逐个尝试替换每个中心位置；遍历所有样本，已经是中心的候选就跳过。
                if candidate in centers:  # 逐个尝试替换每个中心位置；遍历所有样本，已经是中心的候选就跳过。
                    continue  # 逐个尝试替换每个中心位置；遍历所有样本，已经是中心的候选就跳过。
                trial = centers.copy()  # 复制中心列表，在副本里只替换一个位置，以免试验影响当前方案。
                trial[pos] = candidate  # 复制中心列表，在副本里只替换一个位置，以免试验影响当前方案。
                _, trial_distances = assign(matrix, trial)  # 临时按新中心重新分组。下划线表示这里不需要成员编号，只留下试算的距离。
                cost = sum(trial_distances)  # 将试算距离相加；如果总和更小，就记录这次交换和新的最好总和。
                if cost < best_cost:  # 将试算距离相加；如果总和更小，就记录这次交换和新的最好总和。
                    best_cost, best_centers = cost, trial  # 将试算距离相加；如果总和更小，就记录这次交换和新的最好总和。
        if best_centers == centers:  # 所有单次交换都试过仍没改善，就返回当前中心、成员归属和距离总和。这是对单次交换的局部最优。
            return centers, owners, sum(distances)  # 所有单次交换都试过仍没改善，就返回当前中心、成员归属和距离总和。这是对单次交换的局部最优。
        centers = best_centers  # 接受本轮找到的最好交换，进入下一轮。


def k_center(points, k):  # 离散 K-center 也先算距离表，最好半径先设为无穷大。
    """枚举所有 k 个样本中心组合，求最小覆盖半径。适用于小数据集。"""  # 离散 K-center 也先算距离表，最好半径先设为无穷大。  # 函数说明结束，说明文字供阅读和查阅。
    matrix = pairwise(points, k)  # 离散 K-center 也先算距离表，最好半径先设为无穷大。
    best_radius = float("inf")  # 离散 K-center 也先算距离表，最好半径先设为无穷大。
    for centers in combinations(range(len(points)), k):  # 枚举从样本中选出 k 个中心的所有组合。组合数随规模增长很快，适合教学小数据。
        owners, distances = assign(matrix, centers)  # 对当前组合分配每个点到最近中心，并算出各点距离。
        radius = max(distances)  # 取这些距离里最大的一个。最远的点都能覆盖时，其他点也能覆盖，所以它就是当前组合所需的半径。
        if radius < best_radius:  # 若本组合所需半径更小，就一起记下半径、中心与样本归属。
            best_radius, best_centers, best_owners = radius, centers, owners  # 若本组合所需半径更小，就一起记下半径、中心与样本归属。
    return list(best_centers), best_owners, best_radius  # 返回最好的中心、归属和半径。因为遍历了所有组合，这里得到给定样本候选中心下的全局最优半径。


def visualize(points, results):  # 给每种算法分一行子图，共用横纵坐标，把一行画布与一份算法结果配对。
    fig = figure(8.6, 5.1)  # 给每种算法分一行子图，共用横纵坐标，把一行画布与一份算法结果配对。
    axes = fig.subplots(len(results), 1, sharex=True, sharey=True, squeeze=False)  # 给每种算法分一行子图，共用横纵坐标，把一行画布与一份算法结果配对。
    for ax, (name, objective, centers, owners, score) in zip(axes[:, 0], results):  # 给每种算法分一行子图，共用横纵坐标，把一行画布与一份算法结果配对。
        ax.set_title(f"{name}   ·   {objective} {score:g}", fontsize=12)  # 子图标题写上算法名称、目标名称和本次目标值。
        for c, color in zip(sorted(centers), cycle([PURPLE, TEAL, "#ca713b", "#47527f"])):  # 将中心排序后依次分配颜色，颜色用完会循环。
            members = [i for i, owner in enumerate(owners) if owner == c]  # 从所有归属记录中找出属于中心 c 的样本编号，再逐个绘制。
            for i in members:  # 从所有归属记录中找出属于中心 c 的样本编号，再逐个绘制。
                ax.plot([points[c][0], points[i][0]], [points[c][1], points[i][1]],  # 连接中心和成员的坐标，用较淡的线表示归属，线放在点的下方。
                        color=color, lw=2, alpha=.35, zorder=1)  # 连接中心和成员的坐标，用较淡的线表示归属，线放在点的下方。
                ax.annotate(f"P{i+1}", points[i], xytext=(0, 13), textcoords="offset points",  # 在样本点上方写 P 编号，颜色与所属簇一致。
                            ha="center", color=color, fontsize=9)  # 在样本点上方写 P 编号，颜色与所属簇一致。
            ax.scatter(*zip(*(points[i] for i in members)), s=64, color=color, zorder=2)  # 将成员坐标拆成横坐标序列和纵坐标序列，画出该簇样本点。
            ax.scatter(*points[c], s=235, marker="*", facecolor=color, edgecolor="#30274a",  # 把中心再画成有描边的大星形，放在最上层以便辨认。
                       linewidth=1, zorder=3)  # 把中心再画成有描边的大星形，放在最上层以便辨认。
        ax.set_ylabel("坐标 y")  # 设置 y 轴名、边缘留白和刻度数量；在底部子图标出 x 轴名。
        ax.margins(x=.08, y=.6)  # 设置 y 轴名、边缘留白和刻度数量；在底部子图标出 x 轴名。
        ax.locator_params(axis="y", nbins=3)  # 设置 y 轴名、边缘留白和刻度数量；在底部子图标出 x 轴名。
    axes[-1, 0].set_xlabel("坐标 x")  # 设置 y 轴名、边缘留白和刻度数量；在底部子图标出 x 轴名。
    return save_png(fig, "centers.png")  # 保存两种中心的对照图。


EXAMPLE = {  # 定义默认的八个样本坐标及中心数 k=2；默认例子所有点的 y 坐标都是零。
    "points": [(0, 0), (1, 0), (2, 0), (4, 0), (8, 0), (9, 0), (10, 0), (14, 0)],  # 定义默认的八个样本坐标及中心数 k=2；默认例子所有点的 y 坐标都是零。
    "k": 2,  # 定义默认的八个样本坐标及中心数 k=2；默认例子所有点的 y 坐标都是零。
}  # 定义默认的八个样本坐标及中心数 k=2；默认例子所有点的 y 坐标都是零。


def main(inputs=None):  # 选取网页输入或示例，取出样本和 k，并检查每个点是否为绘图所需的二维坐标。
    inputs = EXAMPLE if inputs is None else inputs  # 选取网页输入或示例，取出样本和 k，并检查每个点是否为绘图所需的二维坐标。
    points = inputs["points"]  # 选取网页输入或示例，取出样本和 k，并检查每个点是否为绘图所需的二维坐标。
    k = inputs["k"]  # 选取网页输入或示例，取出样本和 k，并检查每个点是否为绘图所需的二维坐标。
    if any(len(point) != 2 for point in points):  # 选取网页输入或示例，取出样本和 k，并检查每个点是否为绘图所需的二维坐标。
        raise ValueError("聚类可视化需要二维坐标")  # 选取网页输入或示例，取出样本和 k，并检查每个点是否为绘图所需的二维坐标。
    print("样本（从 P1 编号）：", points)  # 打印本次输入与距离度量，准备空列表收集两种算法的结果。
    print(f"中心个数 k = {k}，距离度量为欧氏距离")  # 打印本次输入与距离度量，准备空列表收集两种算法的结果。
    results = []  # 打印本次输入与距离度量，准备空列表收集两种算法的结果。
    for name, method, objective in [("K-medoids", k_medoids, "距离总和"),  # 把两个函数分别与目标名称配对，让同一批点依次接受两种算法处理。
                                    ("离散 K-center", k_center, "最大覆盖距离")]:  # 把两个函数分别与目标名称配对，让同一批点依次接受两种算法处理。
        centers, owners, score = method(points, k)  # 调用本轮选定的函数，得到中心、每个点归谁以及目标值。
        results.append((name, objective, centers, owners, score))  # 保存本轮结果，后面可以用同一批输入画两张子图。
        print(name)  # 打印算法名，按中心列出成员的 P 编号和坐标，并输出本算法对应的目标值。
        for c in sorted(centers):  # 打印算法名，按中心列出成员的 P 编号和坐标，并输出本算法对应的目标值。
            members = ", ".join(f"P{i+1}" for i, owner in enumerate(owners) if owner == c)  # 打印算法名，按中心列出成员的 P 编号和坐标，并输出本算法对应的目标值。
            print(f"  中心 P{c+1} {points[c]}，簇成员：{members}")  # 打印算法名，按中心列出成员的 P 编号和坐标，并输出本算法对应的目标值。
        print(f"  {objective} = {score:.2f}")  # 打印算法名，按中心列出成员的 P 编号和坐标，并输出本算法对应的目标值。
    return visualize(points, results), {"样本数": len(points), "中心数": len(results[0][2]),  # 绘制对照图并返回网页指标。第一个算法的分数是距离总和，第二个的分数是最大覆盖距离，含义不同。
        "K-medoids 距离总和": f"{results[0][-1]:g}", "K-center 覆盖半径": f"{results[1][-1]:g}"}  # 绘制对照图并返回网页指标。第一个算法的分数是距离总和，第二个的分数是最大覆盖距离，含义不同。


if __name__ == "__main__":  # 直接运行时执行默认实验。
    main()  # 直接运行时执行默认实验。
