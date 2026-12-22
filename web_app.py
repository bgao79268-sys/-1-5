"""本地实验网页。每次请求启动一次所选实验，直接读取本次生成的 PNG。"""
import argparse
import base64
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
from urllib.request import urlopen
import webbrowser


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("exp1_distance", "exp2_dtw", "exp3_pca", "exp4_cart", "exp5_centers")
LOCKS = {key: Lock() for key in EXPERIMENTS}
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/lab.js": ("lab.js", "text/javascript")}


def render(key):
    output = StringIO()
    with redirect_stdout(output):
        path, metrics = import_module(key).main()
    image = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"image": "data:image/png;base64," + image, "filename": path.name,
            "metrics": metrics, "output": output.getvalue()}


class LabServer(ThreadingHTTPServer):
    # Windows 下避免第二个进程绑定到已经在使用的同一端口。
    allow_reuse_address = False


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        asset = ASSETS.get(self.path)
        if not asset:
            self.send_error(404)
            return
        name, mime = asset
        self.send_body(200, mime, (ROOT / "web" / name).read_bytes())

    def do_POST(self):
        key = self.path.removeprefix("/api/run/")
        if self.path != "/api/run/" + key or key not in LOCKS:
            self.send_error(404)
            return
        if self.headers.get("X-Lab-Run") != "1":
            self.send_error(400)
            return
        try:
            # 新进程会读取最新保存的 Python 文件，也隔离不同实验的输出。
            with LOCKS[key]:
                job = subprocess.run([sys.executable, "-X", "utf8", __file__, "--render", key],
                                     cwd=ROOT, capture_output=True, timeout=90, check=True)
            self.send_body(200, "application/json", job.stdout)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            error = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            body = json.dumps({"error": error or "实验执行超时，请检查数据规模。"})
            self.send_body(500, "application/json", body.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", choices=EXPERIMENTS, help=argparse.SUPPRESS)
    parser.add_argument("--open", action="store_true", help="启动时在浏览器中打开网页")
    args = parser.parse_args()
    if args.render:
        print(json.dumps(render(args.render), ensure_ascii=True))
        return
    url = "http://127.0.0.1:8765/"
    try:
        server = LabServer(("127.0.0.1", 8765), Handler)
    except OSError:
        # 重复点击 PyCharm 的运行按钮时，复用已启动的同一网页。
        try:
            with urlopen(url, timeout=2) as response:
                same_app = response.read(65536) == (ROOT / "web/index.html").read_bytes()
        except OSError:
            same_app = False
        if same_app:
            print(f"实验网页已在运行 {url}")
            if args.open:
                webbrowser.open(url)
            return
        print("无法启动，请检查端口 8765 是否已被占用。")
        raise
    with server:
        print(f"实验网页已启动 {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
