// 每个浏览器标签页使用独立的 Python 解释器和内存文件系统。
let python;
let ready;

async function start({assets, sources}) {
  const bytes = new Map();
  for (const [name, encoded] of Object.entries(assets)) {
    const packed = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes.set(name, await new Response(stream).arrayBuffer());
  }
  const root = "https://embedded.invalid/";
  // Pyodide 按文件名读取解释器和 wheel，把这些读取解析为内嵌资源。
  self.fetch = async input => {
    const url = new URL(input.url || input, root);
    const name = decodeURIComponent(url.pathname.split("/").pop());
    if (!bytes.has(name)) throw new Error("缺少内置资源 " + name);
    const type = name.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
    return new Response(bytes.get(name), {headers:{"Content-Type":type}});
  };
  for (const name of ["pyodide.js", "pyodide.asm.js"]) {
    const script = URL.createObjectURL(new Blob([bytes.get(name)], {type:"text/javascript"}));
    try { importScripts(script); } finally { URL.revokeObjectURL(script); }
  }
  python = await loadPyodide({indexURL:root});
  await python.loadPackage("matplotlib");
  for (const [name, text] of Object.entries(sources)) python.FS.writeFile(name + ".py", text);
  python.FS.writeFile("lab-font.otf", new Uint8Array(bytes.get("lab-font.otf")));
  await python.runPythonAsync(`
import base64, json
from contextlib import redirect_stdout
from importlib import import_module
from io import StringIO
import plot_style
from matplotlib import font_manager
font_manager.fontManager.addfont("lab-font.otf")
plot_style.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]

def run_experiment(module_name, inputs):
    output = StringIO()
    with redirect_stdout(output):
        path, metrics = import_module(module_name).main(json.loads(inputs))
    return json.dumps(dict(metrics=metrics, output=output.getvalue(), filename=path.name,
                          image="data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()))
`);
}

self.onmessage = async ({data}) => {
  if (data.assets) {
    ready = start(data);
    ready.catch(() => {}); // 初始化失败会作为对应运行请求的错误返回。
    return;
  }
  try {
    await ready;
    const entry = python.globals.get("run_experiment");
    try {
      const result = JSON.parse(entry(data.key, JSON.stringify(data.inputs)));
      self.postMessage({id:data.id, result});
    } finally { entry.destroy(); }
  } catch (err) {
    self.postMessage({id:data.id, error:String(err.message || err)});
  }
};
