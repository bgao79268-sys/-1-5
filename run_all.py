"""运行全部实验，在控制台显示并把同一份输出写入 UTF-8 文本文件。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import exp1_distance
import exp2_dtw
import exp3_pca
import exp4_cart
import exp5_centers


def main():
    experiments = [
        ("一、样本差异性分析", exp1_distance),
        ("二、动态时间规整 DTW", exp2_dtw),
        ("三、主成分分析 PCA", exp3_pca),
        ("四、CART 分类决策树", exp4_cart),
        ("五、K-中心聚类", exp5_centers),
    ]
    output = StringIO()
    with redirect_stdout(output):
        for title, module in experiments:
            print(f"【实验{title}】")
            module.main()
            print()
    print(output.getvalue(), end="")
    Path(__file__).with_name("实验输出.txt").write_text(output.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
