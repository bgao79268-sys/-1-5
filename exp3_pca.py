"""实验三：中心化 → 样本协方差矩阵 → 特征分解 → 投影。"""
import numpy as np

from plot_style import PURPLE, TEAL, figure, save_png


def pca(data, n_components):
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("需要至少两行有限数值构成的二维矩阵")
    if not isinstance(n_components, int) or not 1 <= n_components <= x.shape[1]:
        raise ValueError("保留维数须为 1 到特征数之间的整数")
    mean = x.mean(axis=0)
    centered = x - mean
    covariance = centered.T @ centered / (len(x) - 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0)
    if values.sum() == 0:
        raise ValueError("所有样本相同，总方差为 0，无法计算贡献率")
    components = vectors[:, order[:n_components]].T.copy()
    # 特征向量正负号等价，固定绝对值最大分量为正，方便核对输出。
    for axis in components:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    return mean, covariance, values, values / values.sum(), components, centered @ components.T


def visualize(data, mean, axis, scores, ratios):
    fig = figure(9, 4.4)
    plane, bars = fig.subplots(1, 2, width_ratios=[1.55, 1])
    x = np.asarray(data)
    # 将一维分数还原到原坐标系，虚线表示各样本到第一主轴的投影。
    projected = mean + scores[:, None] * axis
    bounds = np.array([scores.min() - .5, scores.max() + .5])
    line = mean + bounds[:, None] * axis
    plane.plot(*line.T, color=TEAL, lw=1.5, label="第一主轴")
    for point, foot in zip(x, projected):
        plane.plot([point[0], foot[0]], [point[1], foot[1]], ":", color="#857692")
    plane.scatter(*projected.T, facecolors="white", edgecolors=TEAL, s=45, label="投影点")
    plane.scatter(*x.T, color=PURPLE, s=55, zorder=3, label="原始样本")
    plane.set(title="原坐标系中的投影", xlabel="特征 1", ylabel="特征 2", aspect="equal")
    plane.legend(frameon=False, fontsize=9)
    labels = [f"PC{i+1}" for i in range(len(ratios))]
    rects = bars.bar(labels, ratios * 100, width=.5, color=[PURPLE, "#c3adee"])
    bars.bar_label(rects, labels=[f"{v:.2%}" for v in ratios], padding=4)
    bars.set(title="方差贡献率", ylabel="占总方差（%）", ylim=(0, 112))
    return save_png(fig, "pca.png")


EXAMPLE = {
    "data": [[2, 1], [3, 2], [4, 2], [5, 4], [6, 4], [7, 5]],
}


def main(inputs=None):
    inputs = EXAMPLE if inputs is None else inputs
    data = inputs["data"]
    if not data or any(len(row) != 2 for row in data):
        raise ValueError("二维投影图要求每个样本有两个特征")
    mean, cov, values, ratios, axes, scores = pca(data, 1)
    with np.printoptions(precision=4, suppress=True):
        print("原始二维样本：", data)
        print("列均值：", mean)
        print("样本协方差矩阵：\n", cov, sep="")
        print("特征值：", values)
        print("各主成分方差贡献率：", ratios)
        print("第一主成分方向：", axes[0])
        print(f"{len(data)} 个样本的一维投影：", scores[:, 0])
        print(f"降至一维后保留方差：{ratios[0]:.2%}")
    return visualize(data, mean, axes[0], scores[:, 0], ratios), {
        "保留方差": f"{ratios[0]:.2%}", "输入样本": len(data),
        "降维前后": f"{len(mean)} → {scores.shape[1]}", "第一特征值": f"{values[0]:.4f}"}


if __name__ == "__main__":
    main()
