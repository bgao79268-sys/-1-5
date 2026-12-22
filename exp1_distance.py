"""实验一：混合属性的样本差异性（Gower 距离）。"""  # 这份脚本要比较混合类型的样本，输出两两距离。  # 模块说明，概括本实验的目标和算法。
from math import isfinite, nan  # isfinite 检查数值是否有限，nan 用来表示距离没有定义。

from plot_style import SCALE, figure, save_png  # 导入统一色带、建图和保存图片的函数。


def distance_matrix(data, attribute_types):  # 接收两项输入：每行一个样本，以及按列排列的属性类型。
    """按列传入类型。ordinal 用 ('ordinal', 从低到高的等级序列) 表示。

    None 表示缺失。非常量数值列按极差缩放，常量数值列忽略。
    两样本没有任何可比属性时返回 nan，主对角线约定为 0。
    """  # 这是函数说明。None 是缺失标记；没有可比项时距离未定义，用 nan 表示。对角线约定为零。  # 函数说明结束，说明文字供阅读和查阅。
    types = list(attribute_types)  # 将类型和每行数据复制成列表，后面的缩放只修改副本。
    rows = [list(row) for row in data]  # 将类型和每行数据复制成列表，后面的缩放只修改副本。
    if not types or any(len(row) != len(types) for row in rows):  # 检查有没有列类型，以及每行的列数是否与类型数一致。发现问题就停止并提示原因。
        raise ValueError("属性类型须按列给出，且行宽须一致")  # 检查有没有列类型，以及每行的列数是否与类型数一致。发现问题就停止并提示原因。
    # 将数值、有序值统一转换成 [0, 1]，便于逐项比较。
    kinds = []  # 准备记录每一列转换后的比较方法。
    for col, spec in enumerate(types):  # enumerate 同时给出列号 col 和这列的类型 spec。
        values = [row[col] for row in rows if row[col] is not None]  # 从这一列取出非缺失值，求极差时只用这些数。
        if spec == "numeric":  # 如果是数值列，检查是否含无穷或 NaN；缺失值应写 None。
            if not all(isfinite(v) for v in values):  # 如果是数值列，检查是否含无穷或 NaN；缺失值应写 None。
                raise ValueError("数值须有限，缺失请用 None")  # 如果是数值列，检查是否含无穷或 NaN；缺失值应写 None。
            lo, hi = (min(values), max(values)) if values else (0, 0)  # 保存该列最小值和最大值；整列缺失时用两个零占位。
            for row in rows:  # 对每行的有效数值做极差缩放。例如年龄 22 在 18 到 26 之间，结果是 (22−18)/(26−18)=0.5。整列相同就忽略，避免除以零。
                if row[col] is not None:  # 对每行的有效数值做极差缩放。例如年龄 22 在 18 到 26 之间，结果是 (22−18)/(26−18)=0.5。整列相同就忽略，避免除以零。
                    row[col] = (row[col] - lo) / (hi - lo) if hi > lo else None  # 对每行的有效数值做极差缩放。例如年龄 22 在 18 到 26 之间，结果是 (22−18)/(26−18)=0.5。整列相同就忽略，避免除以零。
            kinds.append("scaled")  # 把这一列标记为已缩放，之后可以直接算绝对差。
        elif isinstance(spec, (tuple, list)) and len(spec) == 2 and spec[0] == "ordinal":  # 判断这列是否声明了有序类型和等级表。
            levels = list(spec[1])  # 读出等级表，确认至少两个等级并且没有重复。
            if len(levels) < 2 or len(set(levels)) != len(levels):  # 读出等级表，确认至少两个等级并且没有重复。
                raise ValueError("有序属性需要至少两个不同等级")  # 读出等级表，确认至少两个等级并且没有重复。
            ranks = {value: i / (len(levels) - 1) for i, value in enumerate(levels)}  # 按排名除以最大排名。例如低、中、高分别对应 0、0.5、1。
            for row in rows:  # 逐行处理已有的等级；等级必须在表中，随后用对应分数替换文字。
                if row[col] is not None:  # 逐行处理已有的等级；等级必须在表中，随后用对应分数替换文字。
                    if row[col] not in ranks:  # 逐行处理已有的等级；等级必须在表中，随后用对应分数替换文字。
                        raise ValueError("数据中含未定义的等级")  # 逐行处理已有的等级；等级必须在表中，随后用对应分数替换文字。
                    row[col] = ranks[row[col]]  # 逐行处理已有的等级；等级必须在表中，随后用对应分数替换文字。
            kinds.append("scaled")  # 有序值现在也能按数值差来比较。
        elif spec in ("nominal", "binary", "asymmetric_binary"):  # 普通类别和二元属性保留原值；如果声明为二元，就只接受 0 和 1。记下具体类型供后面区别处理。
            if spec != "nominal" and any(v not in (0, 1) for v in values):  # 普通类别和二元属性保留原值；如果声明为二元，就只接受 0 和 1。记下具体类型供后面区别处理。
                raise ValueError("二元属性只能取 0 或 1")  # 普通类别和二元属性保留原值；如果声明为二元，就只接受 0 和 1。记下具体类型供后面区别处理。
            kinds.append(spec)  # 普通类别和二元属性保留原值；如果声明为二元，就只接受 0 和 1。记下具体类型供后面区别处理。
        else:  # 其他类型没有定义比较方法，所以报告错误。
            raise ValueError(f"未知属性类型 {spec!r}")  # 其他类型没有定义比较方法，所以报告错误。

    matrix = [[0.0] * len(rows) for _ in rows]  # N 个样本建 N 行 N 列的零矩阵；每行独立，对角线保持零。
    for i, row in enumerate(rows):  # 固定第 i 个样本，只与它前面的样本比较。距离对称，每对只需计算一次。
        for j in range(i):  # 固定第 i 个样本，只与它前面的样本比较。距离对称，每对只需计算一次。
            terms = []  # 为当前这对样本新建列表，收集每一项可比属性的差异。
            for a, b, kind in zip(row, rows[j], kinds):  # zip 将两行同一列的值 a、b 与该列的类型一起取出。
                if a is None or b is None:  # 任意一方缺失就跳过这列，不计入本对样本的分母。
                    continue  # 任意一方缺失就跳过这列，不计入本对样本的分母。
                if kind == "asymmetric_binary" and a == b == 0:  # 非对称二元属性只关心事件出现；双方都是 0 时，这列不参与比较。
                    continue  # 非对称二元属性只关心事件出现；双方都是 0 时，这列不参与比较。
                terms.append(abs(a - b) if kind == "scaled" else float(a != b))  # 已缩放的列取绝对差。类别列比较是否不同，相同记 0，不同记 1。
            matrix[i][j] = matrix[j][i] = sum(terms) / len(terms) if terms else nan  # 对有效差异取平均，并把同一个值写进两个对称位置。例如四项是 0.5、0、0.5、1，距离就是 0.5。没有有效项则填 nan。
    return matrix  # 把完整的距离矩阵交还给调用者。


def visualize(matrix):  # 绘图函数直接接收算好的距离矩阵。
    """把距离映射为颜色，格内标出数值；无可比属性用短横线表示。"""  # 绘图函数直接接收算好的距离矩阵。  # 函数说明结束，说明文字供阅读和查阅。
    fig = figure(7.4, 4.5)  # 新建画布，关闭自动布局，指定热力图的位置和大小。
    fig.set_layout_engine(None)  # 新建画布，关闭自动布局，指定热力图的位置和大小。
    ax = fig.add_axes([.11, .04, .65, .87])  # 新建画布，关闭自动布局，指定热力图的位置和大小。
    grid = ax.imshow(matrix, cmap=SCALE, vmin=0, vmax=1)  # 按距离给每个格子上色，固定 0 到 1 的颜色范围。
    labels = [f"S{i+1}" for i in range(len(matrix))]  # 生成 S1、S2 等样本名，用作横纵坐标，并把横坐标放到上方。
    ax.set_xticks(range(len(labels)), labels)  # 生成 S1、S2 等样本名，用作横纵坐标，并把横坐标放到上方。
    ax.set_yticks(range(len(labels)), labels)  # 生成 S1、S2 等样本名，用作横纵坐标，并把横坐标放到上方。
    ax.xaxis.tick_top()  # 生成 S1、S2 等样本名，用作横纵坐标，并把横坐标放到上方。
    ax.tick_params(length=0, pad=7)  # 调整标签与图的间距，隐藏刻度短线。
    for i, row in enumerate(matrix):  # 遍历每个格子，在第 j 列、第 i 行写三位小数；不可比显示横线，深色格用白字。
        for j, value in enumerate(row):  # 遍历每个格子，在第 j 列、第 i 行写三位小数；不可比显示横线，深色格用白字。
            ax.text(j, i, f"{value:.3f}" if isfinite(value) else "—", ha="center",  # 遍历每个格子，在第 j 列、第 i 行写三位小数；不可比显示横线，深色格用白字。
                    va="center", color="white" if value > 0.60 else "#33224f", fontsize=13)  # 遍历每个格子，在第 j 列、第 i 行写三位小数；不可比显示横线，深色格用白字。
    for i in range(1, len(labels)):  # 在相邻行、列中间画白线，让各个格子分得清。
        ax.axhline(i - .5, color="white", lw=2)  # 在相邻行、列中间画白线，让各个格子分得清。
        ax.axvline(i - .5, color="white", lw=2)  # 在相邻行、列中间画白线，让各个格子分得清。
    for spine in ax.spines.values():  # 隐藏外框。
        spine.set_visible(False)  # 隐藏外框。
    bar = fig.colorbar(grid, cax=fig.add_axes([.79, .14, .022, .68]))  # 加颜色标尺，写上“样本距离”，保存 PNG 并返回图片路径。
    bar.set_label("样本距离")  # 加颜色标尺，写上“样本距离”，保存 PNG 并返回图片路径。
    return save_png(fig, "distance.png")  # 加颜色标尺，写上“样本距离”，保存 PNG 并返回图片路径。


EXAMPLE = {  # 默认数据字典。data 的每一行是一个样本，types 的每个元素说明对应一列怎么比较。
    "data": [[18, 'A', '低', 0], [22, 'A', '中', 1], [26, 'B', '高', 0], [None, 'B', '中', 1]],  # 默认数据字典。data 的每一行是一个样本，types 的每个元素说明对应一列怎么比较。
    "types": ['numeric', 'nominal', ('ordinal', ['低', '中', '高']), 'asymmetric_binary'],  # 默认数据字典。data 的每一行是一个样本，types 的每个元素说明对应一列怎么比较。
}  # 默认数据字典。data 的每一行是一个样本，types 的每个元素说明对应一列怎么比较。


def main(inputs=None):  # 进入实验入口。没有传入数据时采用示例，否则读取网页传来的样本和类型。
    inputs = EXAMPLE if inputs is None else inputs  # 进入实验入口。没有传入数据时采用示例，否则读取网页传来的样本和类型。
    data = inputs["data"]  # 进入实验入口。没有传入数据时采用示例，否则读取网页传来的样本和类型。
    types = inputs["types"]  # 进入实验入口。没有传入数据时采用示例，否则读取网页传来的样本和类型。
    if not data:  # 没有样本时提示错误。
        raise ValueError("至少需要一个样本")  # 没有样本时提示错误。
    print("各列属性类型：", types)  # 打印列类型和每个样本，用从 1 开始的编号方便对照。
    for i, row in enumerate(data, 1):  # 打印列类型和每个样本，用从 1 开始的编号方便对照。
        print(f"S{i}  {row}")  # 打印列类型和每个样本，用从 1 开始的编号方便对照。
    matrix = distance_matrix(data, types)  # 调用前面定义的函数，实际算出矩阵。
    print("距离矩阵  " + "  ".join(f"S{i+1: <5}" for i in range(len(data))))  # 打印表头和每一行，矩阵值保留四位小数，仅改变显示精度。
    for i, row in enumerate(matrix, 1):  # 打印表头和每一行，矩阵值保留四位小数，仅改变显示精度。
        print(f"      S{i} " + "  ".join(f"{v:.4f}" for v in row))  # 打印表头和每一行，矩阵值保留四位小数，仅改变显示精度。
    pairs = [(matrix[i][j], j, i) for i in range(len(matrix)) for j in range(i)  # 收集下三角中所有有限距离和对应的样本编号，排除对角线、自身和不可比项。
             if isfinite(matrix[i][j])]  # 收集下三角中所有有限距离和对应的样本编号，排除对角线、自身和不可比项。
    nearest = min(pairs, default=None)  # 取距离最小的一对；若列表为空就返回 None。
    metrics = {"样本数": len(data), "参与分析的属性": len(types),  # 整理网页显示的样本数、属性数、最近样本及距离。下标加一是为了显示为 S1 而不是 S0。
               "最相似的样本": f"S{nearest[1]+1} · S{nearest[2]+1}" if nearest else "无可比样本",  # 整理网页显示的样本数、属性数、最近样本及距离。下标加一是为了显示为 S1 而不是 S0。
               "最小样本间距离": f"{nearest[0]:.4f}" if nearest else "—"}  # 整理网页显示的样本数、属性数、最近样本及距离。下标加一是为了显示为 S1 而不是 S0。
    return visualize(matrix), metrics  # 返回图片路径和指标字典。


if __name__ == "__main__":  # 直接运行这个脚本时执行 main；其他文件导入它时可以自己传入数据。
    main()  # 直接运行这个脚本时执行 main；其他文件导入它时可以自己传入数据。
