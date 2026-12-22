"""实验五：用欧氏距离对比 K-medoids 与离散 K-center。"""
from itertools import combinations, cycle  # 枚举中心组合并轮换配色
from math import dist, isfinite  # 计算欧氏距离及检查数值

from plot_style import PURPLE, TEAL, figure, save_png  # 共用绘图工具

def pairwise(points, k):  # 建立样本间距离表
    if not isinstance(k, int) or not 1 <= k <= len(points):  # 检查中心数范围
        raise ValueError("k 须为 1 到样本数之间的整数")  # 提示输入错误
    if not points[0] or any(len(p) != len(points[0]) or not all(isfinite(v) for v in p)  # 检查维数及坐标值
                            for p in points):  # 遍历所有样本
        raise ValueError("样本须为同维的有限数值向量")  # 提示输入错误
    return [[dist(a, b) for b in points] for a in points]  # 内层循环算一个点 a 到每个点 b 的欧氏距离，外层换起点 a，最终得到方阵

def assign(matrix, centers):  # 这个函数负责在中心已选定时，把每个样本分给最近的中心，并返回距离
    owners = [i if i in centers else min(centers, key=row.__getitem__)  # 如果样本自己是中心，归自己；否则比较候选中心 c 对应的 row[c]，取距离最小的中心下标
              for i, row in enumerate(matrix)]  # 遍历代价矩阵各行
    distances = [row[c] for row, c in zip(matrix, owners)]  # 将每行距离表与已经选好的中心编号配对，用 row[c] 取该样本到所属中心的距离
    return owners, distances  # 返回两张对应列表：每个点归谁、到它有多远

def k_medoids(points, k):  # 通过交换样本中心减小距离总和
    matrix = pairwise(points, k)  # 预计算两两距离
    centers = list(range(k))  # 以前 k 个样本为初始中心
    while True:  # 迭代直至无法改善
        owners, distances = assign(matrix, centers)  # 按当前中心分组
        best_cost, best_centers = sum(distances), centers  # 记录当前总成本
        available = [i for i in range(len(points)) if i not in centers]  # 本轮可替换的样本
        for pos in range(k):  # 逐一尝试替换中心
            for candidate in available:  # 仅尝试当前簇中心以外的样本
                trial = centers.copy()  # 复制当前方案
                trial[pos] = candidate  # 试换一个中心
                _, trial_distances = assign(matrix, trial)  # 临时按新中心重新分组
                cost = sum(trial_distances)  # 计算交换后的距离总和
                if cost < best_cost:  # 判断是否下降
                    best_cost, best_centers = cost, trial  # 记下更好的方案
        if best_centers == centers:  # 没有交换能改善
            return centers, owners, sum(distances)  # 返回局部最优方案
        centers = best_centers  # 接受本轮找到的最好交换，进入下一轮

def k_center(points, k):  # 寻找最小覆盖半径
    matrix = pairwise(points, k)  # 计算距离表
    best_radius = float("inf")  # 初始化最优半径
    for centers in combinations(range(len(points)), k):  # 枚举从样本中选出 k 个中心的所有组合
        owners, distances = assign(matrix, centers)  # 对当前组合分配每个点到最近中心，并算出各点距离
        radius = max(distances)  # 取这些距离里最大的一个
        if radius < best_radius:  # 判断覆盖半径是否缩小
            best_radius, best_centers, best_owners = radius, centers, owners  # 保存最好的半径与分组
    return list(best_centers), best_owners, best_radius  # 返回最好的中心、归属和半径

def visualize(points, results):  # 绘制本次计算结果
    fig = figure(8.6, 5.1)  # 创建画布
    axes = fig.subplots(len(results), 1, sharex=True, sharey=True, squeeze=False)  # 为每种算法分配子图
    for ax, (name, objective, centers, owners, score) in zip(axes[:, 0], results):  # 匹配子图和结果
        ax.set_title(f"{name}   ·   {objective} {score:g}", fontsize=12)  # 子图标题写上算法名称、目标名称和本次目标值
        for c, color in zip(sorted(centers), cycle([PURPLE, TEAL, "#ca713b", "#47527f"])):  # 将中心排序后依次分配颜色，颜色用完会循环
            members = [i for i, owner in enumerate(owners) if owner == c]  # 筛出当前簇成员
            for i in members:  # 逐个画成员
                ax.plot(*zip(points[c], points[i]), color=color, lw=2, alpha=.35, zorder=1)  # 连接中心和成员
                ax.annotate(f"P{i+1}", points[i], xytext=(0, 13), textcoords="offset points",  # 在点上方标注编号
                            ha="center", color=color, fontsize=9)  # 标签使用簇颜色
            ax.scatter(*zip(*(points[i] for i in members)), s=64, color=color, zorder=2)  # 将成员坐标拆成横坐标序列和纵坐标序列，画出该簇样本点
            ax.scatter(*points[c], s=235, marker="*", facecolor=color, edgecolor="#30274a",  # 用大星形标记中心
                       linewidth=1, zorder=3)  # 让中心显示在最上方
        ax.set_ylabel("坐标 y")  # 注明纵坐标
        ax.margins(x=.08, y=.6)  # 调整图边留白
        ax.locator_params(axis="y", nbins=3)  # 限制刻度数量
    axes[-1, 0].set_xlabel("坐标 x")  # 注明横坐标
    return save_png(fig, "centers.png")  # 保存图片并返回路径

EXAMPLE = {  # 默认实验数据
    "points": [(0, 0), (1, 0), (2, 0), (4, 0), (8, 0), (9, 0), (10, 0), (14, 0)],  # 示例样本坐标
    "k": 2,  # 默认选两个中心
}  # 示例数据结束

def main(inputs=None):  # 实验入口
    inputs = EXAMPLE if inputs is None else inputs  # 未传数据时使用示例
    points, k = inputs["points"], inputs["k"]  # 读取样本和中心数
    if any(len(point) != 2 for point in points):  # 选取网页输入或示例，取出样本和 k，并检查每个点是否为绘图所需的二维坐标
        raise ValueError("聚类可视化需要二维坐标")  # 提示输入错误
    print("样本（从 P1 编号）：", points)  # 输出样本坐标
    print(f"中心个数 k = {k}，距离度量为欧氏距离")  # 说明中心数与度量
    results = []  # 收集两种算法的结果
    for name, method, objective in [("K-medoids", k_medoids, "距离总和"),  # 第一种算法比较总距离
                                    ("离散 K-center", k_center, "最大覆盖距离")]:  # 第二种算法比较最大距离
        centers, owners, score = method(points, k)  # 调用本轮选定的函数，得到中心、每个点归谁以及目标值
        results.append((name, objective, centers, owners, score))  # 保存本轮结果，后面可以用同一批输入画两张子图
        print(name)  # 输出算法名
        for c in sorted(centers):  # 按中心编号排列
            members = ", ".join(f"P{i+1}" for i, owner in enumerate(owners) if owner == c)  # 拼接成员编号
            print(f"  中心 P{c+1} {points[c]}，簇成员：{members}")  # 输出中心及其成员
        print(f"  {objective} = {score:.2f}")  # 输出目标值
    return visualize(points, results), {"样本数": len(points), "中心数": len(results[0][2]),  # 返回对照图与样本规模
        "K-medoids 距离总和": f"{results[0][-1]:g}", "K-center 覆盖半径": f"{results[1][-1]:g}"}  # 对照总距离和覆盖半径

if __name__ == "__main__":  # 脚本直接运行时进入实验
    main()  # 运行默认示例
