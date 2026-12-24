"""实验五：用欧氏距离对比 K-medoids 与离散 K-center。"""
from itertools import combinations, cycle  # 导入工具
from math import dist, isfinite  # 导入工具

from plot_style import PURPLE, TEAL, figure, save_png  # 导入工具

def pairwise(points, k):  # 建立样本间距离表
    if not isinstance(k, int) or not 1 <= k <= len(points):  # 检查中心数范围
        raise ValueError("k 须为 1 到样本数之间的整数")  # 提示输入错误
    if not points[0] or any(len(p) != len(points[0]) or not all(isfinite(v) for v in p)  # 检查维数及坐标值
                            for p in points):  # 遍历所有样本
        raise ValueError("样本须为同维的有限数值向量")  # 提示输入错误
    return [[dist(a, b) for b in points] for a in points]  # 按欧氏距离建立两两距离表

def assign(matrix, centers):  # 按最近中心分组
    owners = [i if i in centers else min(centers, key=row.__getitem__)  # 选最近中心；中心样本优先归自身
              for i, row in enumerate(matrix)]  # 遍历各样本的距离行
    distances = [row[c] for row, c in zip(matrix, owners)]  # 取每点到所属中心的距离
    return owners, distances  # 返回所属中心和距离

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
        centers = best_centers  # 接受改进方案，继续交换

def k_center(points, k):  # 寻找最小覆盖半径
    matrix = pairwise(points, k)  # 计算距离表
    best_radius = float("inf")  # 初始化最优半径
    for centers in combinations(range(len(points)), k):  # 枚举 k 个样本中心的全部组合
        owners, distances = assign(matrix, centers)  # 按候选中心分组并取距离
        radius = max(distances)  # 最远样本的距离就是覆盖半径
        if radius < best_radius:  # 判断覆盖半径是否缩小
            best_radius, best_centers, best_owners = radius, centers, owners  # 保存最好的半径与分组
    return list(best_centers), best_owners, best_radius  # 返回最好的中心、归属和半径

def visualize(points, results):  # 绘图
    fig = figure(8.6, 5.1)  # 建图
    axes = fig.subplots(len(results), 1, sharex=True, sharey=True, squeeze=False)  # 为每种算法分配子图
    for ax, (name, objective, centers, owners, score) in zip(axes[:, 0], results):  # 匹配子图和结果
        ax.set_title(f"{name}   ·   {objective} {score:g}", fontsize=12)  # 设置图形
        for c, color in zip(sorted(centers), cycle([PURPLE, TEAL, "#ca713b", "#47527f"])):  # 遍历数据
            members = [i for i, owner in enumerate(owners) if owner == c]  # 筛出当前簇成员
            for i in members:  # 逐个画成员
                ax.plot(*zip(points[c], points[i]), color=color, lw=2, alpha=.35, zorder=1)  # 连接中心和成员
                ax.annotate(f"P{i+1}", points[i], xytext=(0, 13), textcoords="offset points",  # 在点上方标注编号
                            ha="center", color=color, fontsize=9)  # 标签使用簇颜色
            ax.scatter(*zip(*(points[i] for i in members)), s=64, color=color, zorder=2)  # 画散点
            ax.scatter(*points[c], s=235, marker="*", facecolor=color, edgecolor="#30274a",  # 用大星形标记中心
                       linewidth=1, zorder=3)  # 让中心显示在最上方
        ax.set_ylabel("坐标 y")  # 注明纵坐标
        ax.margins(x=.08, y=.6)  # 调整图边留白
        ax.locator_params(axis="y", nbins=3)  # 限制刻度数量
    axes[-1, 0].set_xlabel("坐标 x")  # 注明横坐标
    return save_png(fig, "centers.png")  # 保存 PNG

EXAMPLE = {  # 示例数据
    "points": [(0, 0), (1, 0), (2, 0), (4, 0), (8, 0), (9, 0), (10, 0), (14, 0)],  # 数据或指标
    "k": 2,  # 数据或指标
}  # 数据或指标

def main(inputs=None):  # 实验入口
    inputs = EXAMPLE if inputs is None else inputs  # 选择输入
    points, k = inputs["points"], inputs["k"]  # 读取样本和中心数
    if any(len(point) != 2 for point in points):  # 检查条件
        raise ValueError("聚类可视化需要二维坐标")  # 提示错误
    print("样本（从 P1 编号）：", points)  # 输出结果
    print(f"中心个数 k = {k}，距离度量为欧氏距离")  # 输出结果
    results = []  # 收集两种算法的结果
    for name, method, objective in [("K-medoids", k_medoids, "距离总和"),  # 第一种算法比较总距离
                                    ("离散 K-center", k_center, "最大覆盖距离")]:  # 第二种算法比较最大距离
        centers, owners, score = method(points, k)  # 调用本轮选定的函数
        results.append((name, objective, centers, owners, score))  # 保存本轮结果
        print(name)  # 输出结果
        for c in sorted(centers):  # 按中心编号排列
            members = ", ".join(f"P{i+1}" for i, owner in enumerate(owners) if owner == c)  # 拼接成员编号
            print(f"  中心 P{c+1} {points[c]}，簇成员：{members}")  # 输出结果
        print(f"  {objective} = {score:.2f}")  # 输出结果
    return visualize(points, results), {"样本数": len(points), "中心数": len(results[0][2]),  # 返回图和指标
        "K-medoids 距离总和": f"{results[0][-1]:g}", "K-center 覆盖半径": f"{results[1][-1]:g}"}  # 数据或指标

if __name__ == "__main__":  # 直接运行入口
    main()  # 运行实验
