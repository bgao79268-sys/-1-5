"""实验三：中心化 → 样本协方差矩阵 → 特征分解 → 投影。"""
import numpy as np  # 导入工具

from plot_style import PURPLE, TEAL, figure, save_png  # 导入工具

def pca(data, n_components):  # 选择方差最大的投影方向
    x = np.asarray(data, dtype=float)  # 转成浮点样本矩阵
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():  # 检查二维表、至少两行及有限值
        raise ValueError("需要至少两行有限数值构成的二维矩阵")  # 提示输入错误
    if not isinstance(n_components, int) or not 1 <= n_components <= x.shape[1]:  # 保留维数介于 1 和特征数之间
        raise ValueError("保留维数须为 1 到特征数之间的整数")  # 提示输入错误
    mean = x.mean(axis=0)  # 按列求均值
    centered = x - mean  # 样本减均值，完成中心化
    covariance = centered.T @ centered / (len(x) - 1)  # 转置乘原矩阵，除以 n−1 得协方差
    values, vectors = np.linalg.eigh(covariance)  # 分解得到特征值和特征向量
    order = np.argsort(values)[::-1]  # 按方差从大到小排列下标
    values = np.maximum(values[order], 0)  # 排序并消除微小负误差
    if values.sum() == 0:  # 总方差为零时贡献率未定义
        raise ValueError("所有样本相同，总方差为 0，无法计算贡献率")  # 提示输入错误
    components = vectors[:, order[:n_components]].T.copy()  # 取前几个方向，每行一条主轴
    for axis in components:  # 逐一检查各条主轴
        if axis[np.argmax(np.abs(axis))] < 0:  # 判断最大绝对分量的符号
            axis *= -1  # 统一主轴方向，便于比对
    return mean, covariance, values, values / values.sum(), components, centered @ components.T  # 返回统计量、贡献率、主轴和投影分数

def visualize(data, mean, axis, scores, ratios):  # 绘图
    fig = figure(9, 4.4)  # 建图
    plane, bars = fig.subplots(1, 2, width_ratios=[1.55, 1])  # 左图画投影
    x = np.asarray(data)  # 转换为数值数组
    projected = mean + scores[:, None] * axis  # 一维分数乘主轴方向
    bounds = np.array([scores.min() - .5, scores.max() + .5])  # 向两端延长主轴
    line = mean + bounds[:, None] * axis  # 把端点换算为原坐标
    plane.plot(*line.T, color=TEAL, lw=1.5, label="第一主轴")  # 画线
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
    return save_png(fig, "pca.png")  # 保存 PNG

EXAMPLE = {"data": [[2, 1], [3, 2], [4, 2], [5, 4], [6, 4], [7, 5]]}  # 示例数据

def main(inputs=None):  # 实验入口
    inputs = EXAMPLE if inputs is None else inputs  # 选择输入
    data = inputs["data"]  # 取出样本
    if not data or any(len(row) != 2 for row in data):  # 检查条件
        raise ValueError("二维投影图要求每个样本有两个特征")  # 提示错误
    mean, cov, values, ratios, axes, scores = pca(data, 1)  # 调用 pca(data, 1)
    with np.printoptions(precision=4, suppress=True):  # 设置显示精度
        print("原始二维样本：", data)  # 输出结果
        print("列均值：", mean)  # 输出结果
        print("样本协方差矩阵：\n", cov, sep="")  # 输出结果
        print("特征值：", values)  # 输出结果
        print("各主成分方差贡献率：", ratios)  # 输出结果
        print("第一主成分方向：", axes[0])  # 输出结果
        print(f"{len(data)} 个样本的一维投影：", scores[:, 0])  # 输出结果
        print(f"降至一维后保留方差：{ratios[0]:.2%}")  # 输出结果
    return visualize(data, mean, axes[0], scores[:, 0], ratios), {  # 返回图和指标
        "保留方差": f"{ratios[0]:.2%}", "输入样本": len(data),  # 数据或指标
        "降维前后": f"{len(mean)} → {scores.shape[1]}", "第一特征值": f"{values[0]:.4f}"}  # 数据或指标

if __name__ == "__main__":  # 直接运行入口
    main()  # 运行实验
