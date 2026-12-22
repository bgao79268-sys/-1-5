"""实验四：数值特征的 CART 分类树，以加权基尼不纯度选择二叉切分。"""  # 声明分类树实验，导入类别计数器、数据类、有限数值检查及绘图工具。  # 模块说明，概括本实验的目标和算法。
from collections import Counter  # 声明分类树实验，导入类别计数器、数据类、有限数值检查及绘图工具。
from dataclasses import dataclass  # 声明分类树实验，导入类别计数器、数据类、有限数值检查及绘图工具。
from math import isfinite  # 声明分类树实验，导入类别计数器、数据类、有限数值检查及绘图工具。

from plot_style import PURPLE, TEAL, figure, save_png  # 声明分类树实验，导入类别计数器、数据类、有限数值检查及绘图工具。


@dataclass  # 用数据类表示一个树节点，Python 会根据下面的字段自动生成初始化方法。
class Node:  # 用数据类表示一个树节点，Python 会根据下面的字段自动生成初始化方法。
    label: str  # label 保存该节点样本中的多数类别，走到叶子就用它预测。
    count: int  # count 保存到达此节点的训练样本数。
    feature: int | None = None  # feature 是要检查的特征列下标，None 表示当前没有切分。
    threshold: float | None = None  # threshold 保存切分阈值，例如 2.5。
    left: "Node | None" = None  # left 和 right 分别指向左右子节点，初始为空。
    right: "Node | None" = None  # left 和 right 分别指向左右子节点，初始为空。


def gini(labels):  # 先数各类样本，再算每类比例的平方和，用 1 减去它就是基尼不纯度。全是一类时为 0，两类各半时为 0.5。
    return 1 - sum((n / len(labels)) ** 2 for n in Counter(labels).values())  # 先数各类样本，再算每类比例的平方和，用 1 减去它就是基尼不纯度。全是一类时为 0，两类各半时为 0.5。


def fit_cart(x, y, max_depth=4):  # 输入特征表 x、标签 y 和最大深度，默认最多向下分到第 4 层深度，根的深度是 0。
    if len(x) != len(y) or not x or not x[0] or max_depth < 0:  # 检查行数和标签数相等、输入非空、深度非负。记录列数并检查每行等宽且数值有限。
        raise ValueError("请输入非空特征、对应标签和非负深度")  # 检查行数和标签数相等、输入非空、深度非负。记录列数并检查每行等宽且数值有限。
    width = len(x[0])  # 检查行数和标签数相等、输入非空、深度非负。记录列数并检查每行等宽且数值有限。
    if any(len(row) != width or not all(isfinite(v) for v in row) for row in x):  # 检查行数和标签数相等、输入非空、深度非负。记录列数并检查每行等宽且数值有限。
        raise ValueError("特征矩阵须为等宽的有限数值行")  # 检查行数和标签数相等、输入非空、深度非负。记录列数并检查每行等宽且数值有限。

    def grow(indices, depth):  # 在训练函数内部定义递归函数，专门处理到达当前节点的那部分样本。
        labels = [y[i] for i in indices]  # 用下标从 y 中取出当前节点的类别标签。
        majority = Counter(labels).most_common(1)[0][0]  # most_common(1) 取出现最多的类别和次数，[0][0] 提取其中的类别名。
        node = Node(majority, len(indices))  # 用多数类别和当前样本数创建节点，此时它还没有子树。
        if len(set(labels)) == 1 or depth >= max_depth:  # 类别已全部相同，或达到最大深度，就停止分裂并返回叶子。
            return node  # 类别已全部相同，或达到最大深度，就停止分裂并返回叶子。
        best_score, best = float("inf"), None  # 先把最好分数设为无穷大，表示还没找到候选切分。
        for col in range(width):  # 逐列尝试，取出当前列去重并排序后的值，把每对相邻值作为一个候选切分区间。
            values = sorted({x[i][col] for i in indices})  # 逐列尝试，取出当前列去重并排序后的值，把每对相邻值作为一个候选切分区间。
            for lower, upper in zip(values, values[1:]):  # 逐列尝试，取出当前列去重并排序后的值，把每对相邻值作为一个候选切分区间。
                # 分别减半可避免大数求和溢出；舍入到上端点时保证右分支非空。
                cut = lower / 2 + upper / 2  # 取相邻值的中点做阈值。若浮点舍入使中点跑到区间外，则用较小端点，确保两边都分得到样本。
                if not lower <= cut < upper:  # 取相邻值的中点做阈值。若浮点舍入使中点跑到区间外，则用较小端点，确保两边都分得到样本。
                    cut = lower  # 取相邻值的中点做阈值。若浮点舍入使中点跑到区间外，则用较小端点，确保两边都分得到样本。
                left = [i for i in indices if x[i][col] <= cut]  # 特征值小于等于阈值的样本放左边，大于阈值的放右边，列表里保存样本下标。
                right = [i for i in indices if x[i][col] > cut]  # 特征值小于等于阈值的样本放左边，大于阈值的放右边，列表里保存样本下标。
                score = sum(len(group) * gini([y[i] for i in group])  # 对每个子组算基尼不纯度，再乘这个子组的样本数。大的子组对评价影响更大。
                            for group in (left, right)) / len(indices)  # 把左右组加起来，再除以父节点样本总数，得到此次候选切分的加权平均不纯度。
                if score < best_score:  # 如果这次分数更低，就更新目前最好的分数，并记住列号、阈值和左右分组。
                    best_score, best = score, (col, cut, left, right)  # 如果这次分数更低，就更新目前最好的分数，并记住列号、阈值和左右分组。
        if best is not None:  # 如果确实找到切分，就把选中的特征与阈值写入节点，并取回对应的左右样本。
            node.feature, node.threshold, left, right = best  # 如果确实找到切分，就把选中的特征与阈值写入节点，并取回对应的左右样本。
            node.left = grow(left, depth + 1)  # 分别用左右样本继续建树，深度加一；返回的子树挂回当前节点。
            node.right = grow(right, depth + 1)  # 分别用左右样本继续建树，深度加一；返回的子树挂回当前节点。
        return node  # 把建好的节点传回上一层；没有可用切分时它仍然是叶子。

    return grow(list(range(len(x))), 0)  # 从全部样本和深度 0 开始调用 grow，返回整棵树的根。


def predict(tree, row):  # 预测一个新样本；只要当前节点还有切分特征，就继续往下走。
    while tree.feature is not None:  # 预测一个新样本；只要当前节点还有切分特征，就继续往下走。
        tree = tree.left if row[tree.feature] <= tree.threshold else tree.right  # 按当前节点指定的列和阈值比较，小于等于走左子树，否则走右子树。
    return tree.label  # 到了叶子后，返回这个叶子中训练样本的多数类别。


def print_tree(node, names, prefix=""):  # 打印树的递归入口。遇到叶子就打印预测类别和样本数，并结束这次调用。
    if node.feature is None:  # 打印树的递归入口。遇到叶子就打印预测类别和样本数，并结束这次调用。
        print(f"{prefix}预测 {node.label}（{node.count} 个训练样本）")  # 打印树的递归入口。遇到叶子就打印预测类别和样本数，并结束这次调用。
        return  # 打印树的递归入口。遇到叶子就打印预测类别和样本数，并结束这次调用。
    for symbol, child in [("<=", node.left), (">", node.right)]:  # 对左右分支分别打印条件，再递归打印子节点。每深入一层，前缀多两个空格。
        print(f"{prefix}{names[node.feature]} {symbol} {node.threshold:g}")  # 对左右分支分别打印条件，再递归打印子节点。每深入一层，前缀多两个空格。
        print_tree(child, names, prefix + "  ")  # 对左右分支分别打印条件，再递归打印子节点。每深入一层，前缀多两个空格。


def visualize(tree, names):  # 准备画树，分别用两个列表记录节点和连线。
    """按叶节点从左到右分配位置，每个分支节点位于两个子节点中间。"""  # 准备画树，分别用两个列表记录节点和连线。  # 函数说明结束，说明文字供阅读和查阅。
    nodes, edges = [], []  # 准备画树，分别用两个列表记录节点和连线。
    leaf_count = 0  # 用计数器给叶子从左到右分配位置。

    def place(node, depth):  # 定义摆放节点的递归函数；nonlocal 表示要修改外层的同一个叶子计数器。
        nonlocal leaf_count  # 定义摆放节点的递归函数；nonlocal 表示要修改外层的同一个叶子计数器。
        if node.feature is None:  # 如果是叶子，就占用下一个横坐标，计数器加一。
            x = leaf_count  # 如果是叶子，就占用下一个横坐标，计数器加一。
            leaf_count += 1  # 如果是叶子，就占用下一个横坐标，计数器加一。
        else:  # 如果是分支，就先确定两个孩子的位置，再把父节点摆在它们的中间。
            left = place(node.left, depth + 1)  # 如果是分支，就先确定两个孩子的位置，再把父节点摆在它们的中间。
            right = place(node.right, depth + 1)  # 如果是分支，就先确定两个孩子的位置，再把父节点摆在它们的中间。
            x = (left + right) / 2  # 如果是分支，就先确定两个孩子的位置，再把父节点摆在它们的中间。
            edges.extend([(x, depth, left, "是"), (x, depth, right, "否")])  # 记录从父节点到两个孩子的边，以及“是”“否”标记。
        nodes.append((node, x, depth))  # 保存节点、横坐标和深度，把横坐标返回给它的父节点。
        return x  # 保存节点、横坐标和深度，把横坐标返回给它的父节点。

    place(tree, 0)  # 从根开始排版，再从排好的节点中找出最大深度。
    depth = max(d for _, _, d in nodes)  # 从根开始排版，再从排好的节点中找出最大深度。
    fig = figure(max(7.4, 2.0 * leaf_count), max(4.2, 1.25 * (depth + 1)))  # 根据叶子数量和深度调整画布，倒置纵轴使根在顶部，隐藏普通坐标轴。
    ax = fig.subplots()  # 根据叶子数量和深度调整画布，倒置纵轴使根在顶部，隐藏普通坐标轴。
    ax.set(xlim=(-.67, leaf_count - .33), ylim=(depth + .44, -.42))  # 根据叶子数量和深度调整画布，倒置纵轴使根在顶部，隐藏普通坐标轴。
    ax.axis("off")  # 根据叶子数量和深度调整画布，倒置纵轴使根在顶部，隐藏普通坐标轴。
    for x, d, child_x, answer in edges:  # 遍历每条边，连接父子位置，在中间标出“是”或“否”，用白底衬出文字。
        ax.plot([x, child_x], [d, d + 1], color="#b5a7cb", lw=2)  # 遍历每条边，连接父子位置，在中间标出“是”或“否”，用白底衬出文字。
        ax.text((x + child_x) / 2, d + .53, answer, ha="center", va="center",  # 遍历每条边，连接父子位置，在中间标出“是”或“否”，用白底衬出文字。
                bbox=dict(facecolor="white", edgecolor="none", pad=2))  # 遍历每条边，连接父子位置，在中间标出“是”或“否”，用白底衬出文字。
    for node, x, d in nodes:  # 遍历每个节点。分支显示“哪个特征小于等于多少”，叶子显示预测类别。
        split = node.feature is not None  # 遍历每个节点。分支显示“哪个特征小于等于多少”，叶子显示预测类别。
        label = f"{names[node.feature]} ≤ {node.threshold:g}？" if split else node.label  # 遍历每个节点。分支显示“哪个特征小于等于多少”，叶子显示预测类别。
        ax.text(x, d, f"{label}\n{node.count} 个训练样本", ha="center", va="center",  # 在节点位置写上标签和样本数；用不同颜色的圆角框区分判断节点和叶子。
                color="white" if split else TEAL, linespacing=1.6,  # 在节点位置写上标签和样本数；用不同颜色的圆角框区分判断节点和叶子。
                bbox=dict(boxstyle="round,pad=.55", fc=PURPLE if split else "#e8f6f4",  # 在节点位置写上标签和样本数；用不同颜色的圆角框区分判断节点和叶子。
                          ec="none"))  # 在节点位置写上标签和样本数；用不同颜色的圆角框区分判断节点和叶子。
    return save_png(fig, "cart.png")  # 保存决策树图片并返回路径。


EXAMPLE = {  # 定义教学示例。names 是列名，train 与 labels 配对用于学习，test 与 actual 配对用于检验预测。
    "names": ['练习时数', '已完成作业数'],  # 定义教学示例。names 是列名，train 与 labels 配对用于学习，test 与 actual 配对用于检验预测。
    "train": [[1, 1], [1, 4], [2, 2], [2, 4], [3, 1], [3, 3], [4, 2], [4, 4]],  # 定义教学示例。names 是列名，train 与 labels 配对用于学习，test 与 actual 配对用于检验预测。
    "labels": ['未通过', '未通过', '未通过', '未通过', '未通过', '通过', '通过', '通过'],  # 定义教学示例。names 是列名，train 与 labels 配对用于学习，test 与 actual 配对用于检验预测。
    "test": [[1, 3], [3, 2], [4, 1], [4, 3]],  # 定义教学示例。names 是列名，train 与 labels 配对用于学习，test 与 actual 配对用于检验预测。
    "actual": ['未通过', '通过', '未通过', '通过'],  # 定义教学示例。names 是列名，train 与 labels 配对用于学习，test 与 actual 配对用于检验预测。
}  # 定义教学示例。names 是列名，train 与 labels 配对用于学习，test 与 actual 配对用于检验预测。


def main(inputs=None):  # 从输入字典中分别读出列名、训练样本、训练标签、测试样本和测试标签。没有外部输入就用示例。
    inputs = EXAMPLE if inputs is None else inputs  # 从输入字典中分别读出列名、训练样本、训练标签、测试样本和测试标签。没有外部输入就用示例。
    names = inputs["names"]  # 从输入字典中分别读出列名、训练样本、训练标签、测试样本和测试标签。没有外部输入就用示例。
    train = inputs["train"]  # 从输入字典中分别读出列名、训练样本、训练标签、测试样本和测试标签。没有外部输入就用示例。
    labels = inputs["labels"]  # 从输入字典中分别读出列名、训练样本、训练标签、测试样本和测试标签。没有外部输入就用示例。
    test = inputs["test"]  # 从输入字典中分别读出列名、训练样本、训练标签、测试样本和测试标签。没有外部输入就用示例。
    actual = inputs["actual"]  # 从输入字典中分别读出列名、训练样本、训练标签、测试样本和测试标签。没有外部输入就用示例。
    if not test or len(actual) != len(test) or any(len(row) != len(names) for row in train + test):  # 检查测试集非空、样本与测试标签一一对应、特征列数与列名一致。
        raise ValueError("特征列数须与特征名一致，测试样本与测试标签应一一对应且非空")  # 检查测试集非空、样本与测试标签一一对应、特征列数与列名一致。
    tree = fit_cart(train, labels)  # 用训练样本和标签训练分类树，此时没有使用测试标签。
    print("输入特征：", names)  # 显示特征、训练与测试规模、根节点不纯度以及最终的树结构。
    print(f"训练集 {len(train)} 条，独立测试集 {len(test)} 条（教学模拟数据）")  # 显示特征、训练与测试规模、根节点不纯度以及最终的树结构。
    print(f"根节点基尼不纯度：{gini(labels):.4f}")  # 显示特征、训练与测试规模、根节点不纯度以及最终的树结构。
    print_tree(tree, names)  # 显示特征、训练与测试规模、根节点不纯度以及最终的树结构。
    hits = 0  # 把正确预测次数初始化为 0。
    for row, truth in zip(test, actual):  # 每个测试样本与它的真实标签配对，再用树预测这个样本，得到 guess。
        guess = predict(tree, row)  # 每个测试样本与它的真实标签配对，再用树预测这个样本，得到 guess。
        hits += guess == truth  # 比较预测和真实标签。在加法里 True 计为 1，False 计为 0，所以只在猜对时加一。
        print(f"输入 {row}  真实：{truth}  预测：{guess}")  # 打印逐条预测，再用正确次数除以测试条数得到准确率。默认数据为 4/4。
    print(f"测试准确率：{hits}/{len(test)} = {hits / len(test):.2%}")  # 打印逐条预测，再用正确次数除以测试条数得到准确率。默认数据为 4/4。
    return visualize(tree, names), {"测试准确率": f"{hits / len(test):.0%}",  # 把训练出的树交给绘图函数，同时整理网页所需的准确率、样本数和根节点基尼值。
        "训练 / 测试样本": f"{len(train)} / {len(test)}",  # 把训练出的树交给绘图函数，同时整理网页所需的准确率、样本数和根节点基尼值。
        "预测正确": f"{hits} / {len(test)}", "根节点基尼不纯度": f"{gini(labels):.4f}"}  # 把训练出的树交给绘图函数，同时整理网页所需的准确率、样本数和根节点基尼值。


if __name__ == "__main__":  # 直接运行文件时执行默认实验。
    main()  # 直接运行文件时执行默认实验。
