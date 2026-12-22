const experiments = [
  {key:"exp1_distance", icon:"▦", nav:"样本差异性", title:"样本差异性分析", algorithm:"GOWER DISTANCE",
   summary:"比较混合类型属性，计算任意两个样本之间的距离。", chart:"样本距离热力图",
   caption:"行与列对应同一组样本。颜色越深，两个样本的差异越大；对角线上是各样本与自身的距离。"},
  {key:"exp2_dtw", icon:"∿", nav:"动态时间规整", title:"动态时间规整", algorithm:"DYNAMIC TIME WARPING",
   summary:"沿时间轴对齐两条序列，寻找累计代价最小的路径。", chart:"序列对齐与规整路径",
   caption:"左图按原始下标绘制两条序列。右图的数字是累计代价，橙线经过的格子是回溯得到的最优对齐路径。"},
  {key:"exp3_pca", icon:"↗", nav:"主成分分析", title:"主成分分析", algorithm:"PRINCIPAL COMPONENT ANALYSIS",
   summary:"从特征的协方差出发，找出保留最多样本方差的投影方向。", chart:"主轴投影与方差贡献",
   caption:"紫色实点为原始样本，空心点为样本在第一主轴上的投影。右图展示各主成分解释的方差比例。"},
  {key:"exp4_cart", icon:"⑂", nav:"CART 决策树", title:"CART 决策树", algorithm:"CART CLASSIFICATION TREE",
   summary:"按加权基尼不纯度选择二叉切分，用生成的分类树预测测试样本。", chart:"分类决策树",
   caption:"从根节点向下读取。满足条件走“是”分支，否则走“否”分支。绿色叶节点给出预测类别及到达它的训练样本数。"},
  {key:"exp5_centers", icon:"⁙", nav:"K-中心聚类", title:"K-中心聚类", algorithm:"K-MEDOIDS / DISCRETE K-CENTER",
   summary:"在相同样本中选择中心，比较距离总和与最大覆盖距离两种目标。", chart:"两种中心选择的对照",
   caption:"每行展示一种算法，颜色表示各自的簇，星形标记所选中心。P 编号对应同一批样本，便于比较中心位置的变化。"}
];

const el = id => document.getElementById(id);
const savedData = document.getElementById("saved-results");
const savedResults = savedData ? JSON.parse(savedData.textContent) : null;
if (savedResults) {
  el("run").hidden = true;
  document.querySelector(".rail-foot").lastChild.textContent = "离线查看版";
  document.querySelector(".source p").textContent = "图表和指标来自导出时的实际运行。展开下方“运行输出”可查看完整结果。";
}
let active = experiments[0];
let version = 0;
const links = new Map();
for (const experiment of experiments) {
  const link = document.createElement("a");
  link.href = "#" + experiment.key;
  const icon = document.createElement("span");
  icon.className = "nav-icon";
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = experiment.icon;
  link.append(icon, document.createTextNode(experiment.nav));
  el("nav").append(link);
  links.set(experiment.key, link);
}

function showMetrics(metrics) {
  const rows = Object.entries(metrics).map(([name, value]) => {
    const row = document.createElement("div");
    row.className = "metric";
    const label = document.createElement("dt");
    const number = document.createElement("dd");
    label.textContent = name;
    number.textContent = value;
    row.append(label, number);
    return row;
  });
  el("metrics").replaceChildren(...rows);
}

async function run() {
  const current = active;
  const request = ++version;
  el("chart").hidden = true;
  el("download").hidden = true;
  el("run").disabled = true;
  if (typeof portableLab !== "undefined") portableLab.busy(true);
  el("runlabel").textContent = "运行中";
  el("plotbody").setAttribute("aria-busy", "true");
  el("status").hidden = false;
  el("status").textContent = "正在计算并生成图片…";
  el("output").textContent = "等待本次运行结果…";
  showMetrics({});
  try {
    let data;
    if (typeof portableLab !== "undefined") {
      data = await portableLab.run(current.key);
    } else if (savedResults) {
      data = savedResults[current.key];
    } else {
      const response = await fetch("/api/run/" + current.key, {
        method:"POST", headers:{"X-Lab-Run":"1"}
      });
      data = await response.json();
      if (!response.ok) throw new Error(data.error || "实验运行失败");
    }
    // 快速切换时，已离开的实验可以完成，结果只呈现给对应的页面。
    if (request !== version) return;
    el("chart").src = data.image;
    el("chart").alt = current.chart + "。" + current.caption;
    el("chart").hidden = false;
    el("status").hidden = true;
    el("download").href = data.image;
    el("download").download = data.filename;
    el("download").hidden = false;
    el("output").textContent = data.output;
    showMetrics(data.metrics);
  } catch (error) {
    if (request !== version) return;
    el("status").textContent = "生成失败，请查看运行输出后重试。";
    el("output").textContent = error.message;
    document.querySelector(".console").open = true;
  } finally {
    if (request === version) {
      el("run").disabled = false;
      if (typeof portableLab !== "undefined") portableLab.busy(false);
      el("runlabel").textContent = "重新运行";
      el("plotbody").setAttribute("aria-busy", "false");
    }
  }
}

function selectExperiment() {
  active = experiments.find(item => item.key === location.hash.slice(1)) || experiments[0];
  for (const [key, link] of links) {
    if (key === active.key) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = active.title + " · 数据挖掘实验室";
  el("title").textContent = active.title;
  el("crumb").textContent = active.nav;
  el("algorithm").textContent = active.algorithm;
  el("summary").textContent = active.summary;
  el("chartname").textContent = active.chart;
  el("caption").textContent = active.caption;
  el("scriptname").textContent = active.key + ".py";
  if (typeof portableLab !== "undefined") portableLab.select(active.key);
  run();
}

el("run").addEventListener("click", run);
window.addEventListener("hashchange", selectExperiment);
selectExperiment();
