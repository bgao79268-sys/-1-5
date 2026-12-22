"""生成 docs/index.html。仅维护者重新打包时需要联网及项目 Python 环境。"""
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import gettempdir
from urllib.request import urlopen

from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(gettempdir()) / "datamining-pyodide-0277"
CDN = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"
ALTERNATES = {
    "exp1_distance": {"data": [[10, "红"], [15, "红"], [20, "蓝"]], "types": ["numeric", "nominal"]},
    "exp2_dtw": {"x": [1, 2, 3], "y": [1, 1, 2, 3]},
    "exp3_pca": {"data": [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]},
    "exp4_cart": {"names": ["练习次数"], "train": [[1], [2], [4], [5]],
                  "labels": ["待练习", "待练习", "达标", "达标"],
                  "test": [[2], [4], [5]], "actual": ["待练习", "达标", "待练习"]},
    "exp5_centers": {"points": [[0, 0], [0, 2], [1, 1], [6, 5], [7, 6], [8, 5]], "k": 2},
}


def fetch(url, name, checksum=None):
    path = CACHE / name
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            data = response.read()
        path.write_bytes(data)
    data = path.read_bytes()
    if checksum and sha256(data).hexdigest() != checksum:
        raise ValueError(f"下载文件校验失败：{name}")
    return data


def assets():
    lock = fetch(CDN + "pyodide-lock.json", "pyodide-lock.json")
    packages = json.loads(lock)["packages"]
    files = dict.fromkeys(["pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip"])

    def include(name):
        item = packages[name]
        if item["file_name"] in files:
            return
        files[item["file_name"]] = item["sha256"]
        for dep in item["depends"]:
            include(dep)

    include("matplotlib")
    with ThreadPoolExecutor(6) as pool:
        values = pool.map(lambda item: fetch(CDN + item[0], *item), files.items())
        contents = dict(zip(files, values))
    contents["pyodide-lock.json"] = lock
    font_name = "NotoSansCJKsc-Regular.otf"
    fetch("https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/" + font_name,
          font_name)
    # 保留常用简体汉字、标点及绘图符号，避免携带整个东亚字体集。
    chars = bytes(range(128)).decode() + "→−≤·？"
    chars += b"".join(bytes([hi, lo]) for hi in range(0xa1, 0xf8)
                      for lo in range(0xa1, 0xff)).decode("gb2312", errors="ignore")
    with TTFont(CACHE / font_name) as font:
        sub = subset.Subsetter()
        sub.populate(text=chars)
        sub.subset(font)
        font.save(CACHE / "lab-font.otf")
    contents["lab-font.otf"] = (CACHE / "lab-font.otf").read_bytes()
    return {name: base64.b64encode(gzip.compress(content, compresslevel=7, mtime=0)).decode()
            for name, content in contents.items()}


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def main():
    CACHE.mkdir(exist_ok=True)
    sources = {key: read(key + ".py") for key in [*ALTERNATES, "plot_style"]}
    examples = {}
    for key in ALTERNATES:
        assignment = next(n for n in ast.parse(sources[key]).body if isinstance(n, ast.Assign)
                          and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "EXAMPLE")
        examples[key] = ast.literal_eval(assignment.value)
    data = json.dumps(dict(sources=sources, examples=examples, alternates=ALTERNATES, assets=assets()),
                      ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    licenses = fetch("https://raw.githubusercontent.com/pyodide/pyodide/0.27.7/LICENSE",
                     "PYODIDE-LICENSE.txt").decode()
    licenses += "\nNoto Sans CJK SC\n" + fetch("https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/LICENSE",
                                               "OFL.txt").decode()
    from html import escape
    page = read("web/index.html").replace('<link rel="stylesheet" href="/style.css">',
        "<style>" + read("web/style.css") + read("portable/check.css") + "</style>")
    page = page.replace('<script defer src="/lab.js"></script>', "")
    page = page.replace("本地 Python 环境", "浏览器内运行 Python")
    page = page.replace('<div class="layout">', read("portable/fields.html") + '\n<div class="layout">')
    page = page.replace('<p>在 PyCharm 修改示例数据后，点击“重新运行”即可更新图表。</p>',
                        '<button type="button" class="download" id="view-code">查看 Python 源码</button>')
    page = page.replace('</main>', '<details id="source-panel" class="card console codepanel">'
                        '<summary>Python 源码与逐行注释</summary><p id="python-summary" class="caption"></p>'
                        '<pre id="python-source"></pre></details></main>')
    page = page.replace("</body>", f'<script id="portable-content" type="application/json">{data}</script>'
                        f'<script id="worker-code" type="text/plain">{read("portable/worker.js")}</script>'
                        f'<script>{read("portable/check.js")}\n{read("web/lab.js")}</script>'
                        f'<template id="runtime-licenses">{escape(licenses)}</template>\n</body>')
    target = ROOT / "docs/index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(page, encoding="utf-8")
    print(f"{target.name}  {target.stat().st_size / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
