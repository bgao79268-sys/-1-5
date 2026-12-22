"""重新运行五个实验，并导出可在浏览器中离线打开的单文件网页。"""
import json

from web_app import EXPERIMENTS, ROOT, render


def main():
    results = {key: render(key) for key in EXPERIMENTS}
    payload = json.dumps(results, ensure_ascii=False).replace("<", r"\u003c")
    web = ROOT / "web"
    template = (web / "index.html").read_text(encoding="utf-8")
    style = (web / "style.css").read_text(encoding="utf-8")
    script = (web / "lab.js").read_text(encoding="utf-8")
    page = template.replace('<link rel="stylesheet" href="/style.css">', f"<style>{style}</style>")
    page = page.replace('<script defer src="/lab.js"></script>', "")
    page = page.replace("</body>", f'<script type="application/json" id="saved-results">{payload}</script>\n'
                        f'<script>{script}</script>\n</body>')
    path = ROOT / "数据挖掘实验（离线查看）.html"
    path.write_text(page, encoding="utf-8")
    print(path.name)


if __name__ == "__main__":
    main()
