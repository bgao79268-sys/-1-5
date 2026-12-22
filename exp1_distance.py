"""实验一：混合属性的样本差异性（Gower 距离）。"""
from math import isfinite, nan

from plot_style import SCALE, figure, save_png


def distance_matrix(data, attribute_types):
    """按列传入类型。ordinal 用 ('ordinal', 从低到高的等级序列) 表示。

    None 表示缺失。非常量数值列按极差缩放，常量数值列忽略。
    两样本没有任何可比属性时返回 nan，主对角线约定为 0。
    """
    types = list(attribute_types)
    rows = [list(row) for row in data]
    if not types or any(len(row) != len(types) for row in rows):
        raise ValueError("属性类型须按列给出，且行宽须一致")
    # 将数值、有序值统一转换成 [0, 1]，便于逐项比较。
    kinds = []
    for col, spec in enumerate(types):
        values = [row[col] for row in rows if row[col] is not None]
        if spec == "numeric":
            if not all(isfinite(v) for v in values):
                raise ValueError("数值须有限，缺失请用 None")
            lo, hi = (min(values), max(values)) if values else (0, 0)
            for row in rows:
                if row[col] is not None:
                    row[col] = (row[col] - lo) / (hi - lo) if hi > lo else None
            kinds.append("scaled")
        elif isinstance(spec, (tuple, list)) and len(spec) == 2 and spec[0] == "ordinal":
            levels = list(spec[1])
            if len(levels) < 2 or len(set(levels)) != len(levels):
                raise ValueError("有序属性需要至少两个不同等级")
            ranks = {value: i / (len(levels) - 1) for i, value in enumerate(levels)}
            for row in rows:
                if row[col] is not None:
                    if row[col] not in ranks:
                        raise ValueError("数据中含未定义的等级")
                    row[col] = ranks[row[col]]
            kinds.append("scaled")
        elif spec in ("nominal", "binary", "asymmetric_binary"):
            if spec != "nominal" and any(v not in (0, 1) for v in values):
                raise ValueError("二元属性只能取 0 或 1")
            kinds.append(spec)
        else:
            raise ValueError(f"未知属性类型 {spec!r}")

    matrix = [[0.0] * len(rows) for _ in rows]
    for i, row in enumerate(rows):
        for j in range(i):
            terms = []
            for a, b, kind in zip(row, rows[j], kinds):
                if a is None or b is None:
                    continue
                if kind == "asymmetric_binary" and a == b == 0:
                    continue
                terms.append(abs(a - b) if kind == "scaled" else float(a != b))
            matrix[i][j] = matrix[j][i] = sum(terms) / len(terms) if terms else nan
    return matrix


def visualize(matrix):
    """把距离映射为颜色，格内标出数值；无可比属性用短横线表示。"""
    fig = figure(7.4, 4.5)
    fig.set_layout_engine(None)
    ax = fig.add_axes([.11, .04, .65, .87])
    grid = ax.imshow(matrix, cmap=SCALE, vmin=0, vmax=1)
    labels = [f"S{i+1}" for i in range(len(matrix))]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.3f}" if isfinite(value) else "—", ha="center",
                    va="center", color="white" if value > 0.60 else "#33224f", fontsize=13)
    for i in range(1, len(labels)):
        ax.axhline(i - .5, color="white", lw=2)
        ax.axvline(i - .5, color="white", lw=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(grid, cax=fig.add_axes([.79, .14, .022, .68]))
    bar.set_label("样本距离")
    return save_png(fig, "distance.png")


EXAMPLE = {
    "data": [[18, 'A', '低', 0], [22, 'A', '中', 1], [26, 'B', '高', 0], [None, 'B', '中', 1]],
    "types": ['numeric', 'nominal', ('ordinal', ['低', '中', '高']), 'asymmetric_binary'],
}


def main(inputs=None):
    inputs = EXAMPLE if inputs is None else inputs
    data = inputs["data"]
    types = inputs["types"]
    if not data:
        raise ValueError("至少需要一个样本")
    print("各列属性类型：", types)
    for i, row in enumerate(data, 1):
        print(f"S{i}  {row}")
    matrix = distance_matrix(data, types)
    print("距离矩阵  " + "  ".join(f"S{i+1: <5}" for i in range(len(data))))
    for i, row in enumerate(matrix, 1):
        print(f"      S{i} " + "  ".join(f"{v:.4f}" for v in row))
    pairs = [(matrix[i][j], j, i) for i in range(len(matrix)) for j in range(i)
             if isfinite(matrix[i][j])]
    nearest = min(pairs, default=None)
    metrics = {"样本数": len(data), "参与分析的属性": len(types),
               "最相似的样本": f"S{nearest[1]+1} · S{nearest[2]+1}" if nearest else "无可比样本",
               "最小样本间距离": f"{nearest[0]:.4f}" if nearest else "—"}
    return visualize(matrix), metrics


if __name__ == "__main__":
    main()
