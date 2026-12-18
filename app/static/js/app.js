/* SentinelAI 前端逻辑：数据加载、ECharts 渲染、实时检测与批量检测交互 */
const CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"];
const CLASS_CN = { Normal: "正常流量", DoS: "拒绝服务攻击", Probe: "扫描探测攻击", R2L: "远程未授权访问", U2R: "用户权限提升" };
const CLASS_COLOR = { Normal: "#34d399", DoS: "#f87171", Probe: "#fbbf24", R2L: "#a78bfa", U2R: "#f472b6" };
const CLASS_TAG = { Normal: "normal", DoS: "dos", Probe: "probe", R2L: "r2l", U2R: "u2r" };
const RISK = {
  Normal: ["低风险", "low", "未发现明显攻击特征，建议保持常规监测。"],
  DoS: ["高风险", "high", "疑似拒绝服务攻击：建议核查目的主机连接数与 SYN/REJ 错误率，必要时启用限流与黑洞路由。"],
  Probe: ["中风险", "mid", "疑似扫描探测行为：建议核查源地址的端口/主机扫描记录，并联动防火墙封禁。"],
  R2L: ["高风险", "high", "疑似远程未授权访问：建议排查登录失败次数、敏感文件访问与 guest 登录行为，核查账号安全。"],
  U2R: ["极高危", "high", "疑似权限提升攻击：建议立即隔离主机，排查 root shell、su 尝试与文件创建等提权痕迹。"],
};

const FIELD_GROUPS = [
  { name: "基础连接特征", fields: [
    ["duration", "连接时长 duration"], ["protocol_type", "协议类型 protocol_type"], ["service", "目标服务 service"],
    ["flag", "连接状态 flag"], ["src_bytes", "源→目的字节 src_bytes"], ["dst_bytes", "目的→源字节 dst_bytes"],
    ["land", "同主机同端口 land"], ["wrong_fragment", "错误分片数 wrong_fragment"], ["urgent", "紧急包数 urgent"],
  ]},
  { name: "内容特征", fields: [
    ["hot", "敏感访问数 hot"], ["num_failed_logins", "失败登录 num_failed_logins"], ["logged_in", "登录成功 logged_in"],
    ["num_compromised", "compromised 次数"], ["root_shell", "root_shell"], ["su_attempted", "su_attempted"],
    ["num_root", "root 访问次数 num_root"], ["num_file_creations", "创建文件数"], ["num_shells", "shell 数 num_shells"],
    ["num_access_files", "访问控制文件数"], ["num_outbound_cmds", "出站命令数"], ["is_host_login", "is_host_login"],
    ["is_guest_login", "is_guest_login"],
  ]},
  { name: "时间统计特征（2 秒窗口）", fields: [
    ["count", "同主机连接数 count"], ["srv_count", "同服务连接数 srv_count"], ["serror_rate", "SYN 错误率 serror_rate"],
    ["srv_serror_rate", "同服务 SYN 错误率"], ["rerr_rate", "REJ 错误率 rerr_rate"], ["srv_rerr_rate", "同服务 REJ 错误率"],
    ["same_srv_rate", "同服务连接率"], ["diff_srv_rate", "不同服务率"], ["srv_diff_host_rate", "不同主机率"],
  ]},
  { name: "目的主机统计特征（100 连接窗口）", fields: [
    ["dst_host_count", "目的主机连接数"], ["dst_host_srv_count", "目的主机同服务数"], ["dst_host_same_srv_rate", "同服务率"],
    ["dst_host_diff_srv_rate", "异服务率"], ["dst_host_same_src_port_rate", "同源端口率"], ["dst_host_srv_diff_host_rate", "异主机率"],
    ["dst_host_serror_rate", "目的主机 SYN 错误率"], ["dst_host_srv_serror_rate", "同服务 SYN 错误率"],
    ["dst_host_rerr_rate", "目的主机 REJ 错误率"], ["dst_host_srv_rerr_rate", "同服务 REJ 错误率"],
  ]},
];
const CAT_FIELDS = ["protocol_type", "service", "flag"];

let OVERVIEW = null;
let CATEGORIES = {};
const charts = {};
let batchState = { mode: null, rows: [], downloadId: null, fileName: "" };

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));
const fmtPct = (v, d = 2) => (v * 100).toFixed(d) + "%";
const fmtNum = (v) => Number(v).toLocaleString("en-US");

function initChart(id, option) {
  const el = document.getElementById(id);
  if (!el) return null;
  let c = charts[id];
  if (!c) {
    c = echarts.init(el, null, { renderer: "canvas" });
    charts[id] = c;
  }
  c.setOption(option, true);
  return c;
}

const AXIS = {
  axisLine: { lineStyle: { color: "rgba(120,170,255,.25)" } },
  axisLabel: { color: "#8ea3c4", fontSize: 11 },
  splitLine: { lineStyle: { color: "rgba(120,170,255,.10)" } },
  axisTick: { show: false },
};
const TOOLTIP = {
  backgroundColor: "rgba(10,18,34,.95)", borderColor: "rgba(120,170,255,.35)",
  textStyle: { color: "#e6eefc", fontSize: 12 },
};

/* ---------------- 总览 ---------------- */
async function loadOverview() {
  const res = await fetch("/api/overview");
  OVERVIEW = await res.json();
  CATEGORIES = OVERVIEW.categories || {};
  const ds = OVERVIEW.dataset, m = OVERVIEW.model;

  $("#kpi-samples").innerHTML = `${fmtNum(ds.n_train)}<small> / ${fmtNum(ds.n_test)}</small>`;
  $("#kpi-samples-desc").textContent = `NSL-KDD · 训练集 / 测试集 · ${ds.n_attack_types} 类攻击`;
  $("#kpi-acc").textContent = fmtPct(m.accuracy);
  $("#kpi-f1").textContent = fmtPct(m.macro_f1);
  $("#kpi-feat").innerHTML = `41<small> → </small>${m.n_selected_raw}`;
  $("#kpi-feat-desc").textContent = `编码特征 122 → ${m.n_selected_cols} 维，压缩 ${fmtPct(1 - m.n_selected_cols / ds.n_encoded_features, 1)}`;
  $("#kpi-latency").innerHTML = `${Number(m.infer_ms).toFixed(2)}<small> ms</small>`;
  if (OVERVIEW.github) $("#gh-link").href = OVERVIEW.github;

  // 类别分布
  initChart("chart-dist", {
    tooltip: { ...TOOLTIP, trigger: "axis", axisPointer: { type: "shadow" } },
    legend: { data: ["KDDTrain+", "KDDTest+"], textStyle: { color: "#8ea3c4" }, top: 0, right: 0 },
    grid: { left: 56, right: 16, top: 36, bottom: 28 },
    xAxis: { type: "category", data: CLASSES, ...AXIS },
    yAxis: { type: "value", ...AXIS, axisLabel: { ...AXIS.axisLabel, formatter: (v) => (v >= 1000 ? v / 1000 + "k" : v) } },
    series: [
      { name: "KDDTrain+", type: "bar", data: CLASSES.map((c) => ds.train_dist[c]), itemStyle: { color: "#22d3ee", borderRadius: [4, 4, 0, 0] }, barWidth: 18, label: { show: true, position: "top", color: "#8ea3c4", fontSize: 10 } },
      { name: "KDDTest+", type: "bar", data: CLASSES.map((c) => ds.test_dist[c]), itemStyle: { color: "#8b5cf6", borderRadius: [4, 4, 0, 0] }, barWidth: 18, label: { show: true, position: "top", color: "#8ea3c4", fontSize: 10 } },
    ],
  });

  // 模型对比
  const comp = OVERVIEW.classifier_comparison || [];
  initChart("chart-models", {
    tooltip: { ...TOOLTIP, trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v) => (v * 100).toFixed(2) + "%" },
    legend: { data: ["Accuracy", "Macro-F1"], textStyle: { color: "#8ea3c4" }, top: 0, right: 0 },
    grid: { left: 52, right: 16, top: 36, bottom: 44 },
    xAxis: { type: "category", data: comp.map((c) => c.name), ...AXIS, axisLabel: { ...AXIS.axisLabel, interval: 0, rotate: 16 } },
    yAxis: { type: "value", min: 0, max: 1, ...AXIS, axisLabel: { ...AXIS.axisLabel, formatter: (v) => (v * 100).toFixed(0) + "%" } },
    series: [
      { name: "Accuracy", type: "bar", data: comp.map((c) => +c.accuracy.toFixed(4)), itemStyle: { color: "#22d3ee", borderRadius: [4, 4, 0, 0] }, barWidth: 16, label: { show: true, position: "top", color: "#8ea3c4", fontSize: 10, formatter: (p) => (p.value * 100).toFixed(1) + "%" } },
      { name: "Macro-F1", type: "bar", data: comp.map((c) => +c.macro_f1.toFixed(4)), itemStyle: { color: "#a78bfa", borderRadius: [4, 4, 0, 0] }, barWidth: 16, label: { show: true, position: "top", color: "#8ea3c4", fontSize: 10, formatter: (p) => (p.value * 100).toFixed(1) + "%" } },
    ],
  });

  // 混淆矩阵
  const cm = OVERVIEW.confusion_matrix;
  const cmData = [];
  cm.forEach((row, i) => row.forEach((v, j) => cmData.push([j, i, v])));
  const cmMax = Math.max(...cm.flat());
  initChart("chart-cm", {
    tooltip: { ...TOOLTIP, formatter: (p) => `真实：${CLASSES[p.value[1]]}<br/>预测：${CLASSES[p.value[0]]}<br/>样本数：${p.value[2]}` },
    grid: { left: 70, right: 20, top: 12, bottom: 54 },
    xAxis: { type: "category", data: CLASSES, name: "预测类别", nameTextStyle: { color: "#8ea3c4" }, ...AXIS, splitArea: { show: false } },
    yAxis: { type: "category", data: CLASSES, name: "真实类别", nameTextStyle: { color: "#8ea3c4" }, ...AXIS, inverse: true },
    visualMap: { min: 0, max: cmMax, calculable: false, orient: "horizontal", left: "center", bottom: 0, itemHeight: 8, textStyle: { color: "#8ea3c4", fontSize: 11 }, inRange: { color: ["#0d1a30", "#134e6a", "#0e7490", "#22d3ee"] } },
    series: [{ type: "heatmap", data: cmData, label: { show: true, color: "#e6eefc", fontSize: 11, formatter: (p) => fmtNum(p.value[2]) }, itemStyle: { borderColor: "#0b1526", borderWidth: 2, borderRadius: 4 }, emphasis: { itemStyle: { shadowBlur: 8, shadowColor: "rgba(34,211,238,.5)" } } }],
  });

  // 收敛曲线（总览）
  initChart("chart-conv-overview", convergenceOption(false));

  // 特征重要度
  const imp = (OVERVIEW.feature_importance || []).slice(0, 12).reverse();
  initChart("chart-imp", {
    tooltip: { ...TOOLTIP, trigger: "axis", axisPointer: { type: "shadow" } },
    grid: { left: 128, right: 34, top: 8, bottom: 22 },
    xAxis: { type: "value", ...AXIS },
    yAxis: { type: "category", data: imp.map((d) => d.name), ...AXIS, axisLabel: { ...AXIS.axisLabel, fontSize: 11 } },
    series: [{ type: "bar", data: imp.map((d) => +d.importance.toFixed(1)), itemStyle: { color: new echarts.graphic.LinearGradient(0, 0, 1, 0, [{ offset: 0, color: "#8b5cf6" }, { offset: 1, color: "#22d3ee" }]), borderRadius: [0, 4, 4, 0] }, barWidth: 11, label: { show: true, position: "right", color: "#8ea3c4", fontSize: 10 } }],
  });

  // 最优超参数
  $("#best-params").innerHTML = Object.entries(m.params).map(([k, v]) => `<div class="param"><span>${k}</span><b>${typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(4)) : v}</b></div>`).join("");
  $("#feat-sub").textContent = `保留 ${m.n_selected_raw} / 41 个原始特征`;
  $("#feat-chips").innerHTML = (OVERVIEW.all_raw_features || []).map((f) => `<span class="chip ${m.selected_raw_features.includes(f) ? "on" : ""}">${f}</span>`).join("");

  // 优化页
  renderOptPage();
}

function convergenceOption(tall) {
  const conv = OVERVIEW.convergence || {};
  const colors = { PSO: "#fbbf24", GWO: "#34d399", WOA: "#f472b6", SSA: "#60a5fa", MISSA: "#22d3ee" };
  const series = Object.keys(conv).map((k) => ({
    name: k, type: "line", smooth: true, showSymbol: false, data: conv[k].map((v) => +v.toFixed(4)),
    lineStyle: { width: k === "MISSA" ? 3 : 1.8, color: colors[k] }, itemStyle: { color: colors[k] },
    areaStyle: k === "MISSA" ? { color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: "rgba(34,211,238,.22)" }, { offset: 1, color: "rgba(34,211,238,0)" }]) } : undefined,
    emphasis: { focus: "series" },
  }));
  return {
    tooltip: { ...TOOLTIP, trigger: "axis", valueFormatter: (v) => Number(v).toFixed(4) },
    legend: { data: Object.keys(conv), textStyle: { color: "#8ea3c4" }, top: 0, right: 0 },
    grid: { left: 56, right: 20, top: 36, bottom: 40 },
    xAxis: { type: "category", name: "迭代次数", nameTextStyle: { color: "#8ea3c4" }, boundaryGap: false, data: (conv.MISSA || []).map((_, i) => i), ...AXIS },
    yAxis: { type: "value", name: "最优适应度", nameTextStyle: { color: "#8ea3c4" }, scale: true, ...AXIS },
    series,
  };
}

function renderOptPage() {
  const opt = OVERVIEW.optimizer_comparison || [];
  const abl = OVERVIEW.ablation || [];
  const clf = OVERVIEW.classifier_comparison || [];
  initChart("chart-conv", convergenceOption(true));

  const ot = $("#opt-table");
  ot.querySelector("thead").innerHTML = "<tr><th>算法</th><th class='num'>平均最优适应度</th><th class='num'>标准差</th><th class='num'>最优值</th><th class='num'>平均耗时/s</th><th class='num'>评价次数</th></tr>";
  ot.querySelector("tbody").innerHTML = opt.map((o) => `<tr><td><b style="color:${o.algo === "MISSA" ? "#22d3ee" : "#d5e3fb"}">${o.algo}</b></td><td class="num">${o.mean.toFixed(4)}</td><td class="num">${o.std.toFixed(4)}</td><td class="num">${o.best.toFixed(4)}</td><td class="num">${o.time.toFixed(1)}</td><td class="num">${o.evals}</td></tr>`).join("");

  const at = $("#ablation-table");
  at.querySelector("thead").innerHTML = "<tr><th>算法版本</th><th>改进策略</th><th class='num'>适应度</th><th class='num'>Accuracy</th><th class='num'>Macro-F1</th><th class='num'>特征数</th></tr>";
  at.querySelector("tbody").innerHTML = abl.map((a) => `<tr><td><b style="color:${a.variant === "MISSA" ? "#22d3ee" : "#d5e3fb"}">${a.variant}</b></td><td>${a.desc}</td><td class="num">${a.fitness.toFixed(4)}</td><td class="num">${fmtPct(a.accuracy)}</td><td class="num">${fmtPct(a.macro_f1)}</td><td class="num">${a.n_selected}</td></tr>`).join("");

  const ct = $("#clf-table");
  ct.querySelector("thead").innerHTML = "<tr><th>模型</th><th class='num'>Accuracy</th><th class='num'>Macro-F1</th><th class='num'>Macro-P</th><th class='num'>Macro-R</th><th class='num'>误报率 FPR</th><th class='num'>训练/s</th><th class='num'>推理/ms</th></tr>";
  ct.querySelector("tbody").innerHTML = clf.map((c) => `<tr><td><b style="color:${c.name.includes("MISSA") ? "#22d3ee" : "#d5e3fb"}">${c.name}</b></td><td class="num">${fmtPct(c.accuracy)}</td><td class="num">${fmtPct(c.macro_f1)}</td><td class="num">${fmtPct(c.macro_precision)}</td><td class="num">${fmtPct(c.macro_recall)}</td><td class="num">${fmtPct(c.fpr)}</td><td class="num">${Number(c.train_time).toFixed(1)}</td><td class="num">${Number(c.infer_ms).toFixed(2)}</td></tr>`).join("");

  const m = OVERVIEW.model;
  $("#opt-feat-chips").innerHTML = (OVERVIEW.all_raw_features || []).map((f) => `<span class="chip ${m.selected_raw_features.includes(f) ? "on" : ""}">${f}</span>`).join("");
  $("#opt-params").innerHTML = Object.entries(m.params).map(([k, v]) => `<div class="param"><span>${k}</span><b>${typeof v === "number" ? (Number.isInteger(v) ? v : v.toFixed(4)) : v}</b></div>`).join("");
}

/* ---------------- 实时检测 ---------------- */
function buildForm() {
  const wrap = $("#feature-form");
  wrap.innerHTML = FIELD_GROUPS.map((g) => `
    <div class="field-group">
      <div class="group-name">${g.name}</div>
      <div class="fields">
        ${g.fields.map(([k, label]) => CAT_FIELDS.includes(k)
          ? `<div class="field"><label title="${k}">${label}</label><select id="f-${k}" data-key="${k}">${(CATEGORIES[k] || []).map((v) => `<option value="${v}">${v}</option>`).join("")}</select></div>`
          : `<div class="field"><label title="${k}">${label}</label><input type="number" step="any" id="f-${k}" data-key="${k}" value="0" /></div>`).join("")}
      </div>
    </div>`).join("");
}

function collectFeatures() {
  const out = {};
  $$("#feature-form [data-key]").forEach((el) => {
    const k = el.dataset.key;
    out[k] = CAT_FIELDS.includes(k) ? el.value : Number(el.value || 0);
  });
  return out;
}

function setFeatures(obj) {
  $$("#feature-form [data-key]").forEach((el) => {
    const k = el.dataset.key;
    if (obj[k] !== undefined) el.value = obj[k];
  });
}

async function fillSample(label) {
  const res = await fetch(`/api/samples?label=${encodeURIComponent(label)}`);
  const data = await res.json();
  setFeatures(data.sample.features);
  $("#result-body").style.display = "none";
  $("#result-empty").style.display = "grid";
}

let gaugeChart = null;
async function predict() {
  const btn = $("#btn-predict");
  btn.disabled = true; btn.textContent = "检测中…";
  try {
    const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ features: collectFeatures() }) });
    const data = await res.json();
    renderResult(data);
  } catch (e) {
    alert("检测失败：" + e);
  } finally {
    btn.disabled = false; btn.textContent = "开始检测";
  }
}

function renderResult(d) {
  const label = d.label;
  $("#result-empty").style.display = "none";
  $("#result-body").style.display = "block";
  $("#res-label").textContent = `${label} · ${CLASS_CN[label]}`;
  $("#res-label").style.color = CLASS_COLOR[label];
  const risk = RISK[label];
  const badge = $("#res-risk");
  badge.textContent = risk[0]; badge.className = "badge " + risk[1];

  if (!gaugeChart) gaugeChart = echarts.init($("#chart-gauge"));
  gaugeChart.setOption({
    series: [{
      type: "gauge", startAngle: 90, endAngle: -270, min: 0, max: 100, radius: "96%",
      pointer: { show: false }, progress: { show: true, overlap: false, roundCap: true, clip: false, itemStyle: { color: CLASS_COLOR[label] } },
      axisLine: { lineStyle: { width: 9, color: [[1, "rgba(120,170,255,.14)"]] } },
      splitLine: { show: false }, axisTick: { show: false }, axisLabel: { show: false }, data: [{ value: +(d.confidence * 100).toFixed(1) }],
      detail: { valueAnimation: true, offsetCenter: [0, "-8%"], fontSize: 24, fontWeight: 700, fontFamily: "Consolas", color: "#e6eefc", formatter: "{value}%" },
      title: { show: true, offsetCenter: [0, "24%"], color: "#8ea3c4", fontSize: 11 },
    }],
  });
  gaugeChart.setOption({ series: [{ data: [{ value: +(d.confidence * 100).toFixed(1), name: "置信度" }] }] });

  $("#prob-list").innerHTML = CLASSES.map((c, i) => `
    <div class="prob-item"><span style="color:${c === label ? CLASS_COLOR[c] : "#8ea3c4"}">${c}</span>
      <div class="track"><div class="fill" style="width:${Math.max(0.6, d.proba[i] * 100).toFixed(1)}%;background:${CLASS_COLOR[c]}"></div></div>
      <span class="val">${(d.proba[i] * 100).toFixed(2)}%</span></div>`).join("");

  const contrib = (d.contributions || []).slice(0, 10).reverse();
  initChart("chart-shap", {
    tooltip: { ...TOOLTIP, trigger: "axis", axisPointer: { type: "shadow" }, formatter: (p) => `${p[0].name}<br/>贡献值：${p[0].value > 0 ? "+" : ""}${Number(p[0].value).toFixed(4)}` },
    grid: { left: 132, right: 26, top: 8, bottom: 22 },
    xAxis: { type: "value", ...AXIS, axisLabel: { ...AXIS.axisLabel, formatter: (v) => (v > 0 ? "+" : "") + v } },
    yAxis: { type: "category", data: contrib.map((c) => c.name), ...AXIS, axisLabel: { ...AXIS.axisLabel, fontSize: 11 } },
    series: [{ type: "bar", data: contrib.map((c) => ({ value: +c.value.toFixed(4), itemStyle: { color: c.value >= 0 ? "#f87171" : "#3b82f6", borderRadius: c.value >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4] } })), barWidth: 10 }],
  });
  charts["chart-shap"].resize();
  $("#res-advice").innerHTML = `<b>处置建议：</b>${risk[2]} <span style="color:#5f7394">（红色特征推动模型判定为 ${label}，蓝色特征抑制该判定）</span>`;
}

/* ---------------- 批量检测 ---------------- */
async function loadTestSamples() {
  batchState.mode = "test";
  $("#dropzone").innerHTML = `已载入 <b style="color:#22d3ee">KDDTest+ 抽样 300 条</b>（含 41 维原始特征），点击“开始批量检测”即可分析。`;
}

async function runBatch() {
  if (!batchState.mode) { alert("请先上传 CSV 文件，或点击“载入 KDDTest+ 抽样（300 条）”。"); return; }
  const btn = $("#btn-batch-run");
  btn.disabled = true; btn.textContent = "检测中…";
  try {
    let data;
    if (batchState.mode === "test") {
      const res = await fetch("/api/batch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ use_test: 300 }) });
      data = await res.json();
    } else {
      const fd = new FormData();
      fd.append("file", batchState.file);
      const res = await fetch("/api/batch/file", { method: "POST", body: fd });
      data = await res.json();
    }
    if (data.error) { alert(data.error); return; }
    batchState.rows = data.rows; batchState.downloadId = data.download_id;
    renderBatch(data);
  } catch (e) { alert("批量检测失败：" + e); }
  finally { btn.disabled = false; btn.textContent = "开始批量检测"; }
}

function renderBatch(d) {
  $("#batch-result").style.display = "block";
  $("#bs-total").textContent = fmtNum(d.total);
  $("#bs-attack").textContent = fmtNum(d.attack_count);
  $("#bs-ratio").textContent = fmtPct(d.attack_ratio, 1);
  $("#bs-high").textContent = fmtNum(d.high_risk_count);
  $("#btn-batch-export").style.display = "inline-flex";

  initChart("chart-batch", {
    tooltip: { ...TOOLTIP, trigger: "item", formatter: (p) => `${p.name}：${p.value} 条（${p.percent}%）` },
    legend: { orient: "vertical", right: 8, top: "middle", textStyle: { color: "#8ea3c4" } },
    series: [{
      type: "pie", radius: ["52%", "76%"], center: ["38%", "50%"], avoidLabelOverlap: true,
      itemStyle: { borderColor: "#0f1b30", borderWidth: 3, borderRadius: 5 },
      label: { show: false }, emphasis: { label: { show: true, color: "#e6eefc", fontSize: 13, formatter: "{b}\n{c} 条" } },
      data: CLASSES.map((c) => ({ name: c, value: d.counts[c] || 0, itemStyle: { color: CLASS_COLOR[c] } })),
    }],
  });

  const table = $("#batch-table");
  table.querySelector("thead").innerHTML = "<tr><th>#</th><th>预测类别</th><th>置信度</th><th>风险等级</th><th>真实标签</th><th>判定</th></tr>";
  table.querySelector("tbody").innerHTML = d.rows.slice(0, 200).map((r) => `
    <tr><td>${r.id}</td><td><span class="tag ${CLASS_TAG[r.pred]}">${r.pred}</span></td><td>${(r.confidence * 100).toFixed(2)}%</td>
    <td><span class="badge ${RISK[r.pred][1]}" style="font-size:11px">${RISK[r.pred][0]}</span></td>
    <td>${r.true_label ? `<span class="tag ${CLASS_TAG[r.true_label]}">${r.true_label}</span>` : "-"}</td>
    <td>${r.true_label ? (r.true_label === r.pred ? '<span style="color:#34d399">✓ 正确</span>' : '<span style="color:#f87171">✗ 误判</span>') : "-"}</td></tr>`).join("");
}

/* ---------------- 交互绑定 ---------------- */
function bindEvents() {
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => {
    $$("#tabs button").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    $$(".page").forEach((p) => p.classList.remove("active"));
    $("#page-" + b.dataset.page).classList.add("active");
    setTimeout(() => Object.values(charts).forEach((c) => c && c.resize()), 60);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }));

  $$("[data-fill]").forEach((b) => b.addEventListener("click", () => fillSample(b.dataset.fill)));
  $("#btn-predict").addEventListener("click", predict);
  $("#btn-clear").addEventListener("click", () => {
    $$("#feature-form input").forEach((el) => (el.value = 0));
    $$("#feature-form select").forEach((el) => (el.selectedIndex = 0));
    $("#result-body").style.display = "none"; $("#result-empty").style.display = "grid";
  });

  $("#btn-load-test").addEventListener("click", loadTestSamples);
  $("#btn-batch-run").addEventListener("click", runBatch);
  $("#btn-batch-export").addEventListener("click", () => { if (batchState.downloadId) window.open(`/api/batch/download/${batchState.downloadId}`, "_blank"); });
  $("#btn-choose").addEventListener("click", () => $("#file-input").click());
  $("#file-input").addEventListener("change", (e) => {
    if (e.target.files.length) {
      batchState.mode = "file"; batchState.file = e.target.files[0];
      $("#dropzone").innerHTML = `已选择文件：<b style="color:#22d3ee">${batchState.file.name}</b>（${(batchState.file.size / 1024).toFixed(1)} KB），点击“开始批量检测”即可分析。`;
    }
  });
  const dz = $("#dropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault(); dz.classList.remove("drag");
    if (e.dataTransfer.files.length) {
      batchState.mode = "file"; batchState.file = e.dataTransfer.files[0];
      dz.innerHTML = `已选择文件：<b style="color:#22d3ee">${batchState.file.name}</b>，点击“开始批量检测”即可分析。`;
    }
  });
  window.addEventListener("resize", () => Object.values(charts).forEach((c) => c && c.resize()));
}

window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  await loadOverview();
  buildForm();
});
