const portableLab = (() => {
  const byId = id => document.getElementById(id);
  const payload = JSON.parse(byId("portable-content").textContent);
  const drafts = new Map();
  const alternates = new Map();
  const labels = {data:"样本数据", types:"属性类型（按列）", x:"序列 X", y:"序列 Y",
    train:"训练样本", labels:"训练标签", test:"测试样本", actual:"测试标签",
    names:"特征名称", points:"样本坐标", k:"中心个数 k"};
  const sourceSummaries = {
    exp1_distance:"逐列计算两样本的差异，跳过不可比的属性，再对有效差异取平均。得到的对称矩阵用于画热力图。",
    exp2_dtw:"每个格子的代价是当前配对的绝对差，加上左、上、左上三个前驱中的最小累计代价。填表后从右下角回溯，再把路径画到代价矩阵上。",
    exp3_pca:"按列减均值，计算样本协方差矩阵。选方差最大的特征向量作为主轴，再把样本投影到这条轴上。",
    exp4_cart:"枚举相邻特征值之间的阈值，选择加权基尼不纯度最小的切分。对子节点递归处理，预测时沿分支走到叶子读取类别。",
    exp5_centers:"两个算法都从样本中选中心，并把点分给最近中心。K-medoids 通过交换减小距离总和，离散 K-center 比较各种组合的最大覆盖距离。"
  };
  let selected, worker, nextId = 0;
  const pending = new Map();

  function clearWorker(message) {
    if (worker) worker.terminate();
    worker = null;
    for (const task of pending.values()) {
      clearTimeout(task.timer);
      task.reject(new Error(message));
    }
    pending.clear();
  }
  function prepareWorker() {
    if (worker) return;
    const url = URL.createObjectURL(new Blob([byId("worker-code").textContent], {type:"text/javascript"}));
    worker = new Worker(url);
    URL.revokeObjectURL(url);
    worker.onerror = e => clearWorker(e.message || "浏览器未能启动 Python，请使用新版 Edge 或 Chrome。");
    worker.onmessage = ({data}) => {
      const task = pending.get(data.id);
      if (!task) return;
      pending.delete(data.id);
      clearTimeout(task.timer);
      if (data.error) task.reject(new Error(data.error));
      else task.resolve(data.result);
    };
    worker.postMessage({assets:payload.assets, sources:payload.sources});
  }
  function present(inputs) {
    const rows = [];
    for (const [key, value] of Object.entries(inputs)) {
      const label = document.createElement("label");
      label.textContent = labels[key] || key;
      const field = document.createElement("textarea");
      field.dataset.key = key;
      field.spellcheck = false;
      field.value = value;
      field.rows = Math.max(1, Math.min(5, value.split("\n").length));
      field.oninput = () => { drafts.get(selected)[key] = field.value;
        byId("edit-note").textContent = "数据已修改，点击“运行当前数据”更新结果。"; };
      label.append(field);
      rows.push(label);
    }
    byId("fields").replaceChildren(...rows);
  }
  function editable(values) {
    return Object.fromEntries(Object.entries(values).map(([key, value]) => [key,
      Array.isArray(value) && value.length && Array.isArray(value[0])
      ? "[\n" + value.map(row => "  " + JSON.stringify(row)).join(",\n") + "\n]"
      : JSON.stringify(value)]));
  }
  function select(key) {
    selected = key;
    if (!drafts.has(key)) drafts.set(key, editable(payload.examples[key]));
    present(drafts.get(key));
    // 保留原始换行和空行，行号只由 CSS 显示，不进入复制或运行的源码。
    const lines = payload.sources[key].split(/(?<=\n)/);
    byId("python-source").replaceChildren(...lines.map((text, index) => {
      const line = document.createElement("span");
      line.dataset.line = String(index + 1).padStart(2, "0");
      line.textContent = text;
      return line;
    }));
    byId("python-summary").textContent = sourceSummaries[key];
    byId("edit-note").textContent = "";
  }
  function busy(isBusy) {
    byId("run-data").disabled = isBusy;
    byId("run-data").textContent = isBusy ? "正在运行…" : "运行当前数据";
    byId("alternate").disabled = isBusy;
  }
  function run(key) {
    const inputs = {};
    for (const [field, value] of Object.entries(drafts.get(key))) {
      try {inputs[field] = JSON.parse(value);}
      catch {throw new Error("请检查“" + labels[field] + "”的数据格式，例如数组 [1, 2, 3]，文本使用英文双引号。");}
    }
    byId("edit-note").textContent = "";
    prepareWorker();
    const id = ++nextId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => clearWorker("计算超时，请缩小数据规模再运行。"), 90000);
      pending.set(id, {resolve, reject, timer});
      worker.postMessage({id, key, inputs});
    });
  }
  byId("alternate").onclick = () => {
    const alternate = !alternates.get(selected);
    alternates.set(selected, alternate);
    drafts.set(selected, editable((alternate ? payload.alternates : payload.examples)[selected]));
    present(drafts.get(selected));
    byId("run").click();
  };
  byId("run-data").onclick = () => byId("run").click();
  byId("view-code").onclick = () => {
    byId("source-panel").open = true;
    byId("source-panel").scrollIntoView({block:"start"});
  };
  return {select, run, busy};
})();
