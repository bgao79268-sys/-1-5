"""实验四：数值特征的 CART 分类树，以加权基尼不纯度选择二叉切分。"""
from collections import Counter  # 统计类别频数
from dataclasses import dataclass  # 定义数据类
from math import isfinite  # 检查有限数

from plot_style import PURPLE, TEAL, figure, save_png  # 共用绘图工具

@dataclass  # 自动生成节点初始化方法
class Node:  # 定义树节点
    label: str  # label 保存该节点样本中的多数类别，走到叶子就用它预测
    count: int  # count 保存到达此节点的训练样本数
    feature: int | None = None  # feature 是要检查的特征列下标，None 表示当前没有切分
    threshold: float | None = None  # threshold 保存切分阈值，例如 2.5
    left: "Node | None" = None  # 左子树
    right: "Node | None" = None  # 右子树

def gini(labels):  # 计算类别混杂程度
    return 1 - sum((n / len(labels)) ** 2 for n in Counter(labels).values())  # 1 减去各类占比的平方和

def fit_cart(x, y, max_depth=4):  # 输入特征表 x、标签 y 和最大深度，默认最多向下分到第 4 层深度，根的深度是 0
    if len(x) != len(y) or not x or not x[0] or max_depth < 0:  # 检查行数和标签数相等、输入非空、深度非负
        raise ValueError("请输入非空特征、对应标签和非负深度")  # 提示输入错误
    width = len(x[0])  # 记录特征数
    if any(len(row) != width or not all(isfinite(v) for v in row) for row in x):  # 检查等宽且数值有限
        raise ValueError("特征矩阵须为等宽的有限数值行")  # 提示输入错误

    def grow(indices, depth):  # 在训练函数内部定义递归函数，专门处理到达当前节点的那部分样本
        labels = [y[i] for i in indices]  # 用下标从 y 中取出当前节点的类别标签
        majority = Counter(labels).most_common(1)[0][0]  # most_common(1) 取出现最多的类别和次数，[0][0] 提取其中的类别名
        node = Node(majority, len(indices))  # 用多数类别和当前样本数创建节点，此时它还没有子树
        if len(set(labels)) == 1 or depth >= max_depth:  # 纯节点或达到深度上限
            return node  # 停止切分
        best_score, best = float("inf"), None  # 先把最好分数设为无穷大，表示还没找到候选切分
        for col in range(width):  # 逐列寻找阈值
            values = sorted({x[i][col] for i in indices})  # 排序并去除重复值
            for lower, upper in zip(values, values[1:]):  # 枚举相邻值
                cut = lower / 2 + upper / 2  # 取中点
                if not lower <= cut < upper:  # 检查舍入后的中点
                    cut = lower  # 回退到左端点
                left = [i for i in indices if x[i][col] <= cut]  # 收集左组样本
                right = [i for i in indices if x[i][col] > cut]  # 收集右组样本
                score = sum(len(group) * gini([y[i] for i in group])  # 对每个子组算基尼不纯度，再乘这个子组的样本数
                            for group in (left, right)) / len(indices)  # 把左右组加起来，再除以父节点样本总数，得到此次候选切分的加权平均不纯度
                if score < best_score:  # 判断分数是否改善
                    best_score, best = score, (col, cut, left, right)  # 保留最佳切分
        if best is not None:  # 找到有效切分时
            node.feature, node.threshold, left, right = best  # 写入节点的判断规则
            node.left = grow(left, depth + 1)  # 递归生成左子树
            node.right = grow(right, depth + 1)  # 递归生成右子树
        return node  # 把建好的节点传回上一层；没有可用切分时它仍然是叶子

    return grow(list(range(len(x))), 0)  # 从全部样本和深度 0 开始调用 grow，返回整棵树的根

def predict(tree, row):  # 预测一个样本
    while tree.feature is not None:  # 非叶节点继续判断
        tree = tree.left if row[tree.feature] <= tree.threshold else tree.right  # 按当前节点指定的列和阈值比较，小于等于走左子树，否则走右子树
    return tree.label  # 到了叶子后，返回这个叶子中训练样本的多数类别

def print_tree(node, names, prefix=""):  # 按层级打印树
    if node.feature is None:  # 识别叶节点
        print(f"{prefix}预测 {node.label}（{node.count} 个训练样本）")  # 打印类别和样本数
        return  # 结束当前分支
    for symbol, child in [("<=", node.left), (">", node.right)]:  # 遍历左右条件
        print(f"{prefix}{names[node.feature]} {symbol} {node.threshold:g}")  # 打印判断规则
        print_tree(child, names, prefix + "  ")  # 缩进后输出下一层

def visualize(tree, names):  # 绘制本次计算结果
    nodes, edges = [], []  # 准备画树，分别用两个列表记录节点和连线
    leaf_count = 0  # 用计数器给叶子从左到右分配位置

    def place(node, depth):  # 递归计算节点位置
        nonlocal leaf_count  # 共享叶子计数器
        if node.feature is None:  # 判断是否为叶子
            x = leaf_count  # 给叶子分配横坐标
            leaf_count += 1  # 预留下一个位置
        else:  # 处理内部节点
            left = place(node.left, depth + 1)  # 定位左孩子
            right = place(node.right, depth + 1)  # 定位右孩子
            x = (left + right) / 2  # 父节点置于两者之间
            edges.extend([(x, depth, left, "是"), (x, depth, right, "否")])  # 记录从父节点到两个孩子的边，以及“是”“否”标记
        nodes.append((node, x, depth))  # 保存节点坐标
        return x  # 将位置传回父节点

    place(tree, 0)  # 从根节点布局
    depth = max(d for _, _, d in nodes)  # 求树的最大深度
    fig = figure(max(7.4, 2.0 * leaf_count), max(4.2, 1.25 * (depth + 1)))  # 创建画布
    ax = fig.subplots()  # 新建绘图区
    ax.set(xlim=(-.67, leaf_count - .33), ylim=(depth + .44, -.42))  # 设置布局范围，根节点在上
    ax.axis("off")  # 隐藏坐标轴
    for x, d, child_x, answer in edges:  # 读取分支边
        ax.plot([x, child_x], [d, d + 1], color="#b5a7cb", lw=2)  # 连接父子节点
        ax.text((x + child_x) / 2, d + .53, answer, ha="center", va="center",  # 在线中间标出判断结果
                bbox=dict(facecolor="white", edgecolor="none", pad=2))  # 给边标签加白底
    for node, x, d in nodes:  # 逐个画节点
        split = node.feature is not None  # 检查有无切分
        label = f"{names[node.feature]} ≤ {node.threshold:g}？" if split else node.label  # 选择阈值或类别作为标签
        ax.text(x, d, f"{label}\n{node.count} 个训练样本", ha="center", va="center",  # 写出标签和训练数
                color="white" if split else TEAL, linespacing=1.6,  # 设置文字颜色与间距
                bbox=dict(boxstyle="round,pad=.55", fc=PURPLE if split else "#e8f6f4",  # 选择节点框底色
                          ec="none"))  # 取消边框
    return save_png(fig, "cart.png")  # 保存图片并返回路径

EXAMPLE = {  # 默认实验数据
    "names": ['练习时数', '已完成作业数'],  # 特征列名
    "train": [[1, 1], [1, 4], [2, 2], [2, 4], [3, 1], [3, 3], [4, 2], [4, 4]],  # 训练输入
    "labels": ['未通过', '未通过', '未通过', '未通过', '未通过', '通过', '通过', '通过'],  # 训练标签
    "test": [[1, 3], [3, 2], [4, 1], [4, 3]],  # 测试输入
    "actual": ['未通过', '通过', '未通过', '通过'],  # 测试真实类别
}  # 示例数据结束

def main(inputs=None):  # 实验入口
    inputs = EXAMPLE if inputs is None else inputs  # 未传数据时使用示例
    names = inputs["names"]  # 特征名
    train, labels = inputs["train"], inputs["labels"]  # 训练样本与标签
    test, actual = inputs["test"], inputs["actual"]  # 测试样本与真实标签
    if not test or len(actual) != len(test) or any(len(row) != len(names) for row in train + test):  # 检查测试集非空、样本与测试标签一一对应、特征列数与列名一致
        raise ValueError("特征列数须与特征名一致，测试样本与测试标签应一一对应且非空")  # 提示输入错误
    tree = fit_cart(train, labels)  # 用训练样本和标签训练分类树，此时没有使用测试标签
    print("输入特征：", names)  # 输出输入特征
    print(f"训练集 {len(train)} 条，独立测试集 {len(test)} 条（教学模拟数据）")  # 打印数据集规模
    print(f"根节点基尼不纯度：{gini(labels):.4f}")  # 输出根节点基尼不纯度
    print_tree(tree, names)  # 输出学到的规则
    hits = 0  # 把正确预测次数初始化为 0
    for row, truth in zip(test, actual):  # 配对测试样本和真实标签
        guess = predict(tree, row)  # 预测当前样本
        hits += guess == truth  # 比较预测和真实标签
        print(f"输入 {row}  真实：{truth}  预测：{guess}")  # 打印逐条预测，再用正确次数除以测试条数得到准确率
    print(f"测试准确率：{hits}/{len(test)} = {hits / len(test):.2%}")  # 输出测试准确率
    return visualize(tree, names), {"测试准确率": f"{hits / len(test):.0%}",  # 返回树图和准确率
        "训练 / 测试样本": f"{len(train)} / {len(test)}",  # 记录数据集规模
        "预测正确": f"{hits} / {len(test)}", "根节点基尼不纯度": f"{gini(labels):.4f}"}  # 记录命中数与根节点不纯度

if __name__ == "__main__":  # 脚本直接运行时进入实验
    main()  # 运行默认示例
