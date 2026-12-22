# 数据挖掘期末实验

**[打开五个实验的交互网页](https://bgao79268-sys.github.io/-1-5/)**。选择实验后，可在页面查看 Python 源码、编辑数据、重新运行并下载结果图。

## 在老师的电脑上查看

**只需打开 `docs/index.html`。** 这个单文件可以直接复制到老师电脑，用新版 Edge 或 Chrome 双击打开。选择实验后，点击“换一组示例”立即重新计算，也可以直接编辑数据框后点击“运行当前数据”。“查看 Python 源码”显示当前实际执行的实验脚本，“运行输出”显示完整数值。Python、NumPy、Matplotlib 和图表字体都已内嵌，运行和查看源码均可离线完成。

同一个文件可以作为 GitHub Pages 的首页。在仓库启用 Pages 并选择含 `docs/index.html` 的分支及 `/docs` 发布目录，老师即可通过 Pages 网址使用。数据在访问者自己的浏览器中计算。修改实验脚本后，维护者运行 `.\.venv\Scripts\python.exe portable\build.py` 可重新生成首页。

## 可视化网页

在 PyCharm 选择 **实验网页** 并运行，或在项目终端执行以下命令。浏览器会打开本地地址 <http://127.0.0.1:8765/>。

```powershell
.\.venv\Scripts\python.exe .\web_app.py --open
```

点击左侧实验名会执行对应脚本的 `main()`。每个脚本先计算并打印结果，再将本次结果交给自己文件中的 `visualize()`，生成 PNG 到 `figures` 目录。网页显示图片和指标，可展开完整输出或下载 PNG。修改并保存实验脚本里的示例后，点击 **重新运行** 即可更新；关闭网页后可继续单独运行任意一个脚本出图。网页服务使用本机回环地址，关闭服务后可用同一命令重新启动。

## 在控制台运行

用 PyCharm 打开本目录，选择运行配置 **全部实验**，点击绿色三角按钮。控制台会显示五组结果，同时在本目录生成 UTF-8 文本文件 `实验输出.txt`。如需单独运行，在对应的 `exp*.py` 文件中右键选择运行。每个文件的 `main()` 中都有可替换的示例数据。

项目解释器位于 `.venv\Scripts\python.exe`。也可以直接在本目录的 PowerShell 终端中运行：

```powershell
.\.venv\Scripts\python.exe .\run_all.py
```

本机使用 Python 3.13。复制到另一台 Windows 电脑后，在项目目录重新建立环境：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\run_all.py
```

| 实验 | 入口 | 计算方法和结果读法 |
| --- | --- | --- |
| 样本差异性 | `exp1_distance.py` 的 `distance_matrix(data, attribute_types)` | 每行一个样本，类型按列排列。数值按极差缩放，有序属性按等级缩放，类别按是否相同计分。对可比列取平均。距离越小，样本越相似。 |
| DTW | `exp2_dtw.py` 的 `dtw(x, y)` | 用绝对差作为局部代价，逐格累加左、上、左上三个前驱中的最小值。从右下角回溯得到对齐路径。 |
| PCA | `exp3_pca.py` 的 `pca(data, n_components)` | 示例采用同尺度特征。中心化后对样本协方差矩阵作特征分解，按特征值降序选择投影方向。贡献率为相应特征值占全部特征值之和的比例。 |
| CART 分类树 | `exp4_cart.py` 的 `fit_cart(x, y)` 和 `predict(tree, row)` | 枚举相邻特征值的中点，以子节点样本数为权重，选加权基尼不纯度最小的切分。在单独的测试集上统计预测准确率。 |
| K-中心 | `exp5_centers.py` 的 `k_medoids(points, k)` 和 `k_center(points, k)` | 两种算法均从样本中选中心。前者反复交换中心以降低距离总和，直到单次交换无法改进。后者枚举中心组合，求小样本的最优覆盖半径。 |

实验一接受 `numeric`、`nominal`、`binary`、`asymmetric_binary` 和 `("ordinal", ["低", "中", "高"])` 等类型。用 `None` 表示缺失值。对非对称二元属性，两者同为 0 时忽略该列。例如 S1 和 S2 的四项差异依次为 0.5、0、0.5、1，平均距离为 0.5。

实验四使用人工构造的训练集和测试集，准确率仅描述列出的四个测试样本。
