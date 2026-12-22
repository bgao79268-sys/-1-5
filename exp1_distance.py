"""实验一：混合属性的样本差异性（Gower 距离）。"""
from math import isfinite, nan  # isfinite 检查数值是否有限，nan 用来表示距离没有定义

from plot_style import SCALE, figure, save_png  # 共用绘图工具

def distance_matrix(data, attribute_types):  # 接收两项输入：每行一个样本，以及按列排列的属性类型
    """按列指定类型；None 表示缺失，无可比项的样本对返回 nan。"""
    types = list(attribute_types)  # 复制列类型
    rows = [list(row) for row in data]  # 复制样本，避免修改原表
    if not types or any(len(row) != len(types) for row in rows):  # 检查有没有列类型，以及每行的列数是否与类型数一致
        raise ValueError("属性类型须按列给出，且行宽须一致")  # 提示输入错误
    kinds = []  # 准备记录每一列转换后的比较方法
    for col, spec in enumerate(types):  # enumerate 同时给出列号 col 和这列的类型 spec
        values = [row[col] for row in rows if row[col] is not None]  # 从这一列取出非缺失值，求极差时只用这些数
        if spec == "numeric":  # 处理数值列
            if not all(isfinite(v) for v in values):  # 拒绝无穷值和 NaN
                raise ValueError("数值须有限，缺失请用 None")  # 提示输入错误
            lo, hi = (min(values), max(values)) if values else (0, 0)  # 保存该列最小值和最大值；整列缺失时用两个零占位
            for row in rows:  # 逐行缩放
                if row[col] is not None:  # 只处理非缺失值
                    row[col] = (row[col] - lo) / (hi - lo) if hi > lo else None  # 用极差缩放；常量列忽略
            kinds.append("scaled")  # 把这一列标记为已缩放，之后可以直接算绝对差
        elif isinstance(spec, (tuple, list)) and len(spec) == 2 and spec[0] == "ordinal":  # 判断这列是否声明了有序类型和等级表
            levels = list(spec[1])  # 读取等级顺序
            if len(levels) < 2 or len(set(levels)) != len(levels):  # 等级须至少两个且互不重复
                raise ValueError("有序属性需要至少两个不同等级")  # 提示输入错误
            ranks = {value: i / (len(levels) - 1) for i, value in enumerate(levels)}  # 按排名除以最大排名
            if any(v not in ranks for v in values):  # 检查未知等级
                raise ValueError("数据中含未定义的等级")  # 拒绝未声明等级
            for row in rows:  # 按等级转换此列
                row[col] = ranks.get(row[col]) if row[col] is not None else None  # 保留缺失值
            kinds.append("scaled")  # 后面按数值差比较
        elif spec in ("nominal", "binary", "asymmetric_binary"):  # 处理类别或二元属性
            if spec != "nominal" and any(v not in (0, 1) for v in values):  # 检查二元取值
                raise ValueError("二元属性只能取 0 或 1")  # 提示输入错误
            kinds.append(spec)  # 记录原类型
        else:  # 其他类型没有定义比较方法，所以报告错误
            raise ValueError(f"未知属性类型 {spec!r}")  # 提示输入错误

    matrix = [[0.0] * len(rows) for _ in rows]  # N 个样本建 N 行 N 列的零矩阵；每行独立，对角线保持零
    for i, row in enumerate(rows):  # 选定第一个样本
        for j in range(i):  # 只比较下三角，避免重复
            terms = []  # 为当前这对样本新建列表，收集每一项可比属性的差异
            for a, b, kind in zip(row, rows[j], kinds):  # zip 将两行同一列的值 a、b 与该列的类型一起取出
                if a is None or b is None or (kind == "asymmetric_binary" and a == b == 0):  # 不可比
                    continue  # 跳过该属性
                terms.append(abs(a - b) if kind == "scaled" else float(a != b))  # 已缩放的列取绝对差
            matrix[i][j] = matrix[j][i] = sum(terms) / len(terms) if terms else nan  # 对有效差异取平均，并把同一个值写进两个对称位置
    return matrix  # 把完整的距离矩阵交还给调用者

def visualize(matrix):  # 绘制本次计算结果
    """把距离映射为颜色，格内标出数值；无可比属性用短横线表示。"""
    fig = figure(7.4, 4.5)  # 创建画布
    fig.set_layout_engine(None)  # 手动布局
    ax = fig.add_axes([.11, .04, .65, .87])  # 指定矩阵绘图区
    grid = ax.imshow(matrix, cmap=SCALE, vmin=0, vmax=1)  # 按距离给每个格子上色，固定 0 到 1 的颜色范围
    labels = [f"S{i+1}" for i in range(len(matrix))]  # 生成样本标签
    ax.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)), yticklabels=labels)  # 标出样本编号
    ax.xaxis.tick_top()  # 标签放在上方
    ax.tick_params(length=0, pad=7)  # 调整标签与图的间距，隐藏刻度短线
    for i, row in enumerate(matrix):  # 遍历矩阵行
        for j, value in enumerate(row):  # 读取每个格子的值
            ax.text(j, i, f"{value:.3f}" if isfinite(value) else "—", ha="center",  # 写三位小数或缺失标记
                    va="center", color="white" if value > 0.60 else "#33224f", fontsize=13)  # 深色格使用白字
    for i in range(1, len(labels)):  # 遍历格子边界
        ax.axhline(i - .5, color="white", lw=2)  # 画水平分隔线
        ax.axvline(i - .5, color="white", lw=2)  # 画竖直分隔线
    ax.spines[:].set_visible(False)  # 隐藏外框
    bar = fig.colorbar(grid, cax=fig.add_axes([.79, .14, .022, .68]))  # 添加颜色标尺
    bar.set_label("样本距离")  # 注明色标含义
    return save_png(fig, "distance.png")  # 保存图片并返回路径

EXAMPLE = {  # 默认实验数据
    "data": [[18, 'A', '低', 0], [22, 'A', '中', 1], [26, 'B', '高', 0], [None, 'B', '中', 1]],  # 四个示例样本
    "types": ['numeric', 'nominal', ('ordinal', ['低', '中', '高']), 'asymmetric_binary'],  # 依次指定各列类型
}  # 示例数据结束

def main(inputs=None):  # 实验入口
    inputs = EXAMPLE if inputs is None else inputs  # 未传数据时使用示例
    data, types = inputs["data"], inputs["types"]  # 取样本及列类型
    if not data:  # 没有样本时提示错误
        raise ValueError("至少需要一个样本")  # 提示输入错误
    print("各列属性类型：", types)  # 输出各列属性类型
    for i, row in enumerate(data, 1):  # 样本编号从 1 开始
        print(f"S{i}  {row}")  # 显示输入行
    matrix = distance_matrix(data, types)  # 调用前面定义的函数，实际算出矩阵
    print("距离矩阵  " + "  ".join(f"S{i+1: <5}" for i in range(len(data))))  # 输出列名
    for i, row in enumerate(matrix, 1):  # 遍历矩阵各行
        print(f"      S{i} " + "  ".join(f"{v:.4f}" for v in row))  # 格式化输出距离
    pairs = [(matrix[i][j], j, i) for i in range(len(matrix)) for j in range(i)  # 列出不同样本对的距离与下标
             if isfinite(matrix[i][j])]  # 忽略不可比较的距离
    nearest = min(pairs, default=None)  # 取距离最小的一对；若列表为空就返回 None
    metrics = {"样本数": len(data), "参与分析的属性": len(types),  # 记录样本数与列数
               "最相似的样本": f"S{nearest[1]+1} · S{nearest[2]+1}" if nearest else "无可比样本",  # 显示最相似样本的编号
               "最小样本间距离": f"{nearest[0]:.4f}" if nearest else "—"}  # 记录最小距离
    return visualize(matrix), metrics  # 返回图片路径和指标字典

if __name__ == "__main__":  # 脚本直接运行时进入实验
    main()  # 运行默认示例
