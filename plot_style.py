"""各实验共用字体、配色和 PNG 导出；绘图逻辑位于各实验脚本。"""
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

PURPLE, TEAL, INK = "#7147d8", "#167d82", "#30274a"
SCALE = LinearSegmentedColormap.from_list("distance", ["#f5f1ff", "#a88ae9", "#5430ab"])
rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 11, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#d4ccdf", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": "#615971", "ytick.color": "#615971",
    "axes.titlelocation": "left", "axes.titlepad": 14,
})


def figure(width=8, height=4.4):
    return Figure(figsize=(width, height), layout="constrained")


def save_png(fig, filename):
    folder = Path(__file__).resolve().parent / "figures"
    folder.mkdir(exist_ok=True)
    target = folder / filename
    with NamedTemporaryFile(dir=folder, suffix=".png", delete=False) as temp:
        path = Path(temp.name)
    try:
        fig.savefig(path, dpi=160, facecolor="white")
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)
    print(f"图片已保存：figures/{filename}")
    return target
