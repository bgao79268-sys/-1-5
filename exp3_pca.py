"""实验三：中心化 → 样本协方差矩阵 → 特征分解 → 投影。"""  # 本实验用 NumPy 做矩阵运算，代码里的 np 是它的简称。  # 模块说明，概括本实验的目标和算法。
import numpy as np  # 本实验用 NumPy 做矩阵运算，代码里的 np 是它的简称。

from plot_style import PURPLE, TEAL, figure, save_png  # 导入颜色和绘图工具。


def pca(data, n_components):  # 定义 PCA，输入样本矩阵和希望保留的主成分个数。
    x = np.asarray(data, dtype=float)  # 将输入变成浮点数组，便于做均值、矩阵乘法和特征分解。
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():  # 要求输入是二维表、有至少两个样本，并且数值有限；两个样本是计算样本协方差所需的最低数量。
        raise ValueError("需要至少两行有限数值构成的二维矩阵")  # 要求输入是二维表、有至少两个样本，并且数值有限；两个样本是计算样本协方差所需的最低数量。
    if not isinstance(n_components, int) or not 1 <= n_components <= x.shape[1]:  # 检查保留维数是整数，且不超过原始特征数。
        raise ValueError("保留维数须为 1 到特征数之间的整数")  # 检查保留维数是整数，且不超过原始特征数。
    mean = x.mean(axis=0)  # axis=0 表示沿样本这一维求平均，每一列得到自己的均值。
    centered = x - mean  # 每一行减去同一组列均值，使每个特征以零为中心。例如 [2,1] 减 [4.5,3] 得到 [−2.5,−2]。
    covariance = centered.T @ centered / (len(x) - 1)  # .T 是转置，@ 是矩阵乘法。把各列的偏差两两相乘再求和，除以样本数减一，得到样本协方差矩阵。
    values, vectors = np.linalg.eigh(covariance)  # 对实对称协方差矩阵做特征分解。特征向量给方向，特征值给沿该方向的方差。
    order = np.argsort(values)[::-1]  # argsort 得到从小到大的下标；倒序后可以先选方差最大的方向。
    values = np.maximum(values[order], 0)  # 按刚才的顺序排列特征值，将浮点误差可能带来的微小负值截为 0。
    if values.sum() == 0:  # 总方差为零时没有变化可解释，贡献率会出现除以零，所以提示错误。
        raise ValueError("所有样本相同，总方差为 0，无法计算贡献率")  # 总方差为零时没有变化可解释，贡献率会出现除以零，所以提示错误。
    components = vectors[:, order[:n_components]].T.copy()  # 按排序下标取前几个特征向量，把它们转置成每行一个方向并复制保存。
    # 特征向量正负号等价，固定绝对值最大分量为正，方便核对输出。
    for axis in components:  # 遍历每个方向，找到绝对值最大的分量。若它为负就把整个方向反向，让输出符号统一；投影轴代表的直线不变。
        if axis[np.argmax(np.abs(axis))] < 0:  # 遍历每个方向，找到绝对值最大的分量。若它为负就把整个方向反向，让输出符号统一；投影轴代表的直线不变。
            axis *= -1  # 遍历每个方向，找到绝对值最大的分量。若它为负就把整个方向反向，让输出符号统一；投影轴代表的直线不变。
    return mean, covariance, values, values / values.sum(), components, centered @ components.T  # 返回均值、协方差、特征值、各自的方差占比、主轴和投影分数。最后的矩阵乘法是用每个中心化样本与主轴做点积。


def visualize(data, mean, axis, scores, ratios):  # 创建左右两张图，左图更宽，并把原样本转成数组。
    fig = figure(9, 4.4)  # 创建左右两张图，左图更宽，并把原样本转成数组。
    plane, bars = fig.subplots(1, 2, width_ratios=[1.55, 1])  # 创建左右两张图，左图更宽，并把原样本转成数组。
    x = np.asarray(data)  # 创建左右两张图，左图更宽，并把原样本转成数组。
    # 将一维分数还原到原坐标系，虚线表示各样本到第一主轴的投影。
    projected = mean + scores[:, None] * axis  # 一维分数乘主轴方向，再加均值，就得到原坐标系中的投影点。None 在这里增加一个维度，使每个分数能乘整个方向向量。
    bounds = np.array([scores.min() - .5, scores.max() + .5])  # 取比分数范围稍宽的两个端点，并转换成原坐标，用来画主轴线。
    line = mean + bounds[:, None] * axis  # 取比分数范围稍宽的两个端点，并转换成原坐标，用来画主轴线。
    plane.plot(*line.T, color=TEAL, lw=1.5, label="第一主轴")  # 将端点的横纵坐标拆开，连成第一主轴。
    for point, foot in zip(x, projected):  # 把每个样本与它自己的投影点配对，画虚线显示投影距离。
        plane.plot([point[0], foot[0]], [point[1], foot[1]], ":", color="#857692")  # 把每个样本与它自己的投影点配对，画虚线显示投影距离。
    plane.scatter(*projected.T, facecolors="white", edgecolors=TEAL, s=45, label="投影点")  # 分别画投影点和原始样本；空心点与实心点帮助区分两者。
    plane.scatter(*x.T, color=PURPLE, s=55, zorder=3, label="原始样本")  # 分别画投影点和原始样本；空心点与实心点帮助区分两者。
    plane.set(title="原坐标系中的投影", xlabel="特征 1", ylabel="特征 2", aspect="equal")  # 设置坐标和图例；横纵轴等比例，几何方向不会被拉歪。
    plane.legend(frameon=False, fontsize=9)  # 设置坐标和图例；横纵轴等比例，几何方向不会被拉歪。
    labels = [f"PC{i+1}" for i in range(len(ratios))]  # 生成 PC1、PC2 等标签，把比例乘 100 画柱子并标出百分数。y 上限略高于 100，为文字留空间。
    rects = bars.bar(labels, ratios * 100, width=.5, color=[PURPLE, "#c3adee"])  # 生成 PC1、PC2 等标签，把比例乘 100 画柱子并标出百分数。y 上限略高于 100，为文字留空间。
    bars.bar_label(rects, labels=[f"{v:.2%}" for v in ratios], padding=4)  # 生成 PC1、PC2 等标签，把比例乘 100 画柱子并标出百分数。y 上限略高于 100，为文字留空间。
    bars.set(title="方差贡献率", ylabel="占总方差（%）", ylim=(0, 112))  # 生成 PC1、PC2 等标签，把比例乘 100 画柱子并标出百分数。y 上限略高于 100，为文字留空间。
    return save_png(fig, "pca.png")  # 保存 PCA 图并返回路径。


EXAMPLE = {  # 默认数据有六行，每行两个数，对应六个二维样本。
    "data": [[2, 1], [3, 2], [4, 2], [5, 4], [6, 4], [7, 5]],  # 默认数据有六行，每行两个数，对应六个二维样本。
}  # 默认数据有六行，每行两个数，对应六个二维样本。


def main(inputs=None):  # 读取输入并检查每行恰好两个特征，因为这张投影图在二维平面上绘制。
    inputs = EXAMPLE if inputs is None else inputs  # 读取输入并检查每行恰好两个特征，因为这张投影图在二维平面上绘制。
    data = inputs["data"]  # 读取输入并检查每行恰好两个特征，因为这张投影图在二维平面上绘制。
    if not data or any(len(row) != 2 for row in data):  # 读取输入并检查每行恰好两个特征，因为这张投影图在二维平面上绘制。
        raise ValueError("二维投影图要求每个样本有两个特征")  # 读取输入并检查每行恰好两个特征，因为这张投影图在二维平面上绘制。
    mean, cov, values, ratios, axes, scores = pca(data, 1)  # 调用 pca(data, 1)，指定只保留第一主成分，并分别接收六项输出。
    with np.printoptions(precision=4, suppress=True):  # 在下面的打印区域内显示四位小数并抑制小数的科学计数法，计算精度不受影响。
        print("原始二维样本：", data)  # 依次打印本次输入、各列均值、协方差矩阵、特征值、方差贡献率、第一主成分方向。axes[0] 就是第一条主轴。
        print("列均值：", mean)  # 依次打印本次输入、各列均值、协方差矩阵、特征值、方差贡献率、第一主成分方向。axes[0] 就是第一条主轴。
        print("样本协方差矩阵：\n", cov, sep="")  # 依次打印本次输入、各列均值、协方差矩阵、特征值、方差贡献率、第一主成分方向。axes[0] 就是第一条主轴。
        print("特征值：", values)  # 依次打印本次输入、各列均值、协方差矩阵、特征值、方差贡献率、第一主成分方向。axes[0] 就是第一条主轴。
        print("各主成分方差贡献率：", ratios)  # 依次打印本次输入、各列均值、协方差矩阵、特征值、方差贡献率、第一主成分方向。axes[0] 就是第一条主轴。
        print("第一主成分方向：", axes[0])  # 依次打印本次输入、各列均值、协方差矩阵、特征值、方差贡献率、第一主成分方向。axes[0] 就是第一条主轴。
        print(f"{len(data)} 个样本的一维投影：", scores[:, 0])  # scores[:, 0] 取所有行的第 0 列，即每个样本在第一主轴上的一维分数。
        print(f"降至一维后保留方差：{ratios[0]:.2%}")  # 将第一主成分的方差比例格式化为百分数，例如 0.9836 显示为 98.36%。
    return visualize(data, mean, axes[0], scores[:, 0], ratios), {  # 将本次的方向和分数送去画图，并返回网页上的方差占比、样本数、降维前后维数及第一特征值。
        "保留方差": f"{ratios[0]:.2%}", "输入样本": len(data),  # 将本次的方向和分数送去画图，并返回网页上的方差占比、样本数、降维前后维数及第一特征值。
        "降维前后": f"{len(mean)} → {scores.shape[1]}", "第一特征值": f"{values[0]:.4f}"}  # 将本次的方向和分数送去画图，并返回网页上的方差占比、样本数、降维前后维数及第一特征值。


if __name__ == "__main__":  # 直接启动文件时运行默认实验。
    main()  # 直接启动文件时运行默认实验。
