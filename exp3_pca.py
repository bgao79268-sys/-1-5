"""实验三：中心化 → 样本协方差矩阵 → 特征分解 → 投影。"""
import numpy as np  # 本实验用 NumPy 做矩阵运算，代码里的 np 是它的简称

from plot_style import PURPLE, TEAL, figure, save_png  # 共用绘图工具

def pca(data, n_components):  # 定义 PCA，输入样本矩阵和希望保留的主成分个数
    x = np.asarray(data, dtype=float)  # 将输入变成浮点数组，便于做均值、矩阵乘法和特征分解
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():  # 要求输入是二维表、有至少两个样本，并且数值有限；两个样本是计算样本协方差所需的最低数量
        raise ValueError("需要至少两行有限数值构成的二维矩阵")  # 提示输入错误
    if not isinstance(n_components, int) or not 1 <= n_components <= x.shape[1]:  # 检查保留维数是整数，且不超过原始特征数
        raise ValueError("保留维数须为 1 到特征数之间的整数")  # 提示输入错误
    mean = x.mean(axis=0)  # axis=0 表示沿样本这一维求平均，每一列得到自己的均值
    centered = x - mean  # 每一行减去同一组列均值，使每个特征以零为中心
    covariance = centered.T @ centered / (len(x) - 1)  # 对中心化矩阵作内积，除以 n−1 得到样本协方差
    values, vectors = np.linalg.eigh(covariance)  # 对实对称协方差矩阵做特征分解
    order = np.argsort(values)[::-1]  # argsort 得到从小到大的下标；倒序后可以先选方差最大的方向
    values = np.maximum(values[order], 0)  # 按刚才的顺序排列特征值，将浮点误差可能带来的微小负值截为 0
    if values.sum() == 0:  # 总方差为零时没有变化可解释，贡献率会出现除以零，所以提示错误
        raise ValueError("所有样本相同，总方差为 0，无法计算贡献率")  # 提示输入错误
    components = vectors[:, order[:n_components]].T.copy()  # 按排序下标取前几个特征向量，把它们转置成每行一个方向并复制保存
    for axis in components:  # 逐一检查各条主轴
        if axis[np.argmax(np.abs(axis))] < 0:  # 判断最大绝对分量的符号
            axis *= -1  # 统一主轴方向，便于比对
    return mean, covariance, values, values / values.sum(), components, centered @ components.T  # 返回均值、协方差、特征值、各自的方差占比、主轴和投影分数

def visualize(data, mean, axis, scores, ratios):  # 绘制本次计算结果
    fig = figure(9, 4.4)  # 创建画布
    plane, bars = fig.subplots(1, 2, width_ratios=[1.55, 1])  # 左图画投影，右图画贡献率
    x = np.asarray(data)  # 转换为数值数组
    projected = mean + scores[:, None] * axis  # 一维分数乘主轴方向，再加均值，就得到原坐标系中的投影点
    bounds = np.array([scores.min() - .5, scores.max() + .5])  # 向两端延长主轴
    line = mean + bounds[:, None] * axis  # 把端点换算为原坐标
    plane.plot(*line.T, color=TEAL, lw=1.5, label="第一主轴")  # 将端点的横纵坐标拆开，连成第一主轴
    for point, foot in zip(x, projected):  # 为每个样本找到投影点
        plane.plot(*zip(point, foot), ":", color="#857692")  # 连接原点位与投影点
    plane.scatter(*projected.T, facecolors="white", edgecolors=TEAL, s=45, label="投影点")  # 空心点表示投影
    plane.scatter(*x.T, color=PURPLE, s=55, zorder=3, label="原始样本")  # 实心点表示原样本
    plane.set(title="原坐标系中的投影", xlabel="特征 1", ylabel="特征 2", aspect="equal")  # 横纵坐标等比例
    plane.legend(frameon=False, fontsize=9)  # 显示图例
    labels = [f"PC{i+1}" for i in range(len(ratios))]  # 生成主成分编号
    rects = bars.bar(labels, ratios * 100, width=.5, color=[PURPLE, "#c3adee"])  # 绘制贡献率柱状图
    bars.bar_label(rects, labels=[f"{v:.2%}" for v in ratios], padding=4)  # 标注百分比
    bars.set(title="方差贡献率", ylabel="占总方差（%）", ylim=(0, 112))  # 设置百分比坐标
    return save_png(fig, "pca.png")  # 保存图片并返回路径

EXAMPLE = {"data": [[2, 1], [3, 2], [4, 2], [5, 4], [6, 4], [7, 5]]}  # 默认二维样本

def main(inputs=None):  # 实验入口
    inputs = EXAMPLE if inputs is None else inputs  # 未传数据时使用示例
    data = inputs["data"]  # 取出样本
    if not data or any(len(row) != 2 for row in data):  # 检查绘图所需的二维输入
        raise ValueError("二维投影图要求每个样本有两个特征")  # 提示输入错误
    mean, cov, values, ratios, axes, scores = pca(data, 1)  # 调用 pca(data, 1)，指定只保留第一主成分，并分别接收六项输出
    with np.printoptions(precision=4, suppress=True):  # 在下面的打印区域内显示四位小数并抑制小数的科学计数法，计算精度不受影响
        print("原始二维样本：", data)  # 输出原始二维样本
        print("列均值：", mean)  # 输出列均值
        print("样本协方差矩阵：\n", cov, sep="")  # 输出样本协方差矩阵
        print("特征值：", values)  # 输出特征值
        print("各主成分方差贡献率：", ratios)  # 输出各主成分方差贡献率
        print("第一主成分方向：", axes[0])  # 输出第一主成分方向
        print(f"{len(data)} 个样本的一维投影：", scores[:, 0])  # scores[:, 0] 取所有行的第 0 列，即每个样本在第一主轴上的一维分数
        print(f"降至一维后保留方差：{ratios[0]:.2%}")  # 输出降至一维后保留方差
    return visualize(data, mean, axes[0], scores[:, 0], ratios), {  # 返回投影图与统计量
        "保留方差": f"{ratios[0]:.2%}", "输入样本": len(data),  # 记录保留方差和样本数
        "降维前后": f"{len(mean)} → {scores.shape[1]}", "第一特征值": f"{values[0]:.4f}"}  # 记录维数变化和最大特征值

if __name__ == "__main__":  # 脚本直接运行时进入实验
    main()  # 运行默认示例
