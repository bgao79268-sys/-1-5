"""实验四：数值特征的 CART 分类树，以加权基尼不纯度选择二叉切分。"""
from collections import Counter
from dataclasses import dataclass
from math import isfinite

from plot_style import PURPLE, TEAL, figure, save_png


@dataclass
class Node:
    label: str
    count: int
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None


def gini(labels):
    return 1 - sum((n / len(labels)) ** 2 for n in Counter(labels).values())


def fit_cart(x, y, max_depth=4):
    if len(x) != len(y) or not x or not x[0] or max_depth < 0:
        raise ValueError("请输入非空特征、对应标签和非负深度")
    width = len(x[0])
    if any(len(row) != width or not all(isfinite(v) for v in row) for row in x):
        raise ValueError("特征矩阵须为等宽的有限数值行")

    def grow(indices, depth):
        labels = [y[i] for i in indices]
        majority = Counter(labels).most_common(1)[0][0]
        node = Node(majority, len(indices))
        if len(set(labels)) == 1 or depth >= max_depth:
            return node
        best_score, best = float("inf"), None
        for col in range(width):
            values = sorted({x[i][col] for i in indices})
            for lower, upper in zip(values, values[1:]):
                # 分别减半可避免大数求和溢出；舍入到上端点时保证右分支非空。
                cut = lower / 2 + upper / 2
                if not lower <= cut < upper:
                    cut = lower
                left = [i for i in indices if x[i][col] <= cut]
                right = [i for i in indices if x[i][col] > cut]
                score = sum(len(group) * gini([y[i] for i in group])
                            for group in (left, right)) / len(indices)
                if score < best_score:
                    best_score, best = score, (col, cut, left, right)
        if best is not None:
            node.feature, node.threshold, left, right = best
            node.left = grow(left, depth + 1)
            node.right = grow(right, depth + 1)
        return node

    return grow(list(range(len(x))), 0)


def predict(tree, row):
    while tree.feature is not None:
        tree = tree.left if row[tree.feature] <= tree.threshold else tree.right
    return tree.label


def print_tree(node, names, prefix=""):
    if node.feature is None:
        print(f"{prefix}预测 {node.label}（{node.count} 个训练样本）")
        return
    for symbol, child in [("<=", node.left), (">", node.right)]:
        print(f"{prefix}{names[node.feature]} {symbol} {node.threshold:g}")
        print_tree(child, names, prefix + "  ")


def visualize(tree, names):
    """按叶节点从左到右分配位置，每个分支节点位于两个子节点中间。"""
    nodes, edges = [], []
    leaf_count = 0

    def place(node, depth):
        nonlocal leaf_count
        if node.feature is None:
            x = leaf_count
            leaf_count += 1
        else:
            left = place(node.left, depth + 1)
            right = place(node.right, depth + 1)
            x = (left + right) / 2
            edges.extend([(x, depth, left, "是"), (x, depth, right, "否")])
        nodes.append((node, x, depth))
        return x

    place(tree, 0)
    depth = max(d for _, _, d in nodes)
    fig = figure(max(7.4, 2.0 * leaf_count), max(4.2, 1.25 * (depth + 1)))
    ax = fig.subplots()
    ax.set(xlim=(-.67, leaf_count - .33), ylim=(depth + .44, -.42))
    ax.axis("off")
    for x, d, child_x, answer in edges:
        ax.plot([x, child_x], [d, d + 1], color="#b5a7cb", lw=2)
        ax.text((x + child_x) / 2, d + .53, answer, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
    for node, x, d in nodes:
        split = node.feature is not None
        label = f"{names[node.feature]} ≤ {node.threshold:g}？" if split else node.label
        ax.text(x, d, f"{label}\n{node.count} 个训练样本", ha="center", va="center",
                color="white" if split else TEAL, linespacing=1.6,
                bbox=dict(boxstyle="round,pad=.55", fc=PURPLE if split else "#e8f6f4",
                          ec="none"))
    return save_png(fig, "cart.png")


EXAMPLE = {
    "names": ['练习时数', '已完成作业数'],
    "train": [[1, 1], [1, 4], [2, 2], [2, 4], [3, 1], [3, 3], [4, 2], [4, 4]],
    "labels": ['未通过', '未通过', '未通过', '未通过', '未通过', '通过', '通过', '通过'],
    "test": [[1, 3], [3, 2], [4, 1], [4, 3]],
    "actual": ['未通过', '通过', '未通过', '通过'],
}


def main(inputs=None):
    inputs = EXAMPLE if inputs is None else inputs
    names = inputs["names"]
    train = inputs["train"]
    labels = inputs["labels"]
    test = inputs["test"]
    actual = inputs["actual"]
    if not test or len(actual) != len(test) or any(len(row) != len(names) for row in train + test):
        raise ValueError("特征列数须与特征名一致，测试样本与测试标签应一一对应且非空")
    tree = fit_cart(train, labels)
    print("输入特征：", names)
    print(f"训练集 {len(train)} 条，独立测试集 {len(test)} 条（教学模拟数据）")
    print(f"根节点基尼不纯度：{gini(labels):.4f}")
    print_tree(tree, names)
    hits = 0
    for row, truth in zip(test, actual):
        guess = predict(tree, row)
        hits += guess == truth
        print(f"输入 {row}  真实：{truth}  预测：{guess}")
    print(f"测试准确率：{hits}/{len(test)} = {hits / len(test):.2%}")
    return visualize(tree, names), {"测试准确率": f"{hits / len(test):.0%}",
        "训练 / 测试样本": f"{len(train)} / {len(test)}",
        "预测正确": f"{hits} / {len(test)}", "根节点基尼不纯度": f"{gini(labels):.4f}"}


if __name__ == "__main__":
    main()
