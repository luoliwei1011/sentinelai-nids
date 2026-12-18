// 系统截图与演示视频录制脚本
// 用法：node tools/ui_demo.js shots   → 输出 paper_assets/figs/fig-ui-*.png
//       node tools/ui_demo.js video   → 输出 tools/videos/demo.webm（再由 ffmpeg 转 mp4）
const { chromium } = require("playwright");
const path = require("path");
const fs = require("fs");

const BASE = path.resolve(__dirname, "..");
const URL = process.env.APP_URL || "http://127.0.0.1:8000";
const mode = process.argv[2] || "shots";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function caption(page, text, show = true) {
  await page.evaluate(({ text, show }) => {
    let el = document.getElementById("demo-caption");
    if (!el) {
      el = document.createElement("div");
      el.id = "demo-caption";
      el.style.cssText = "position:fixed;left:50%;bottom:26px;transform:translateX(-50%);z-index:9999;padding:10px 22px;border-radius:999px;background:rgba(7,13,25,.88);border:1px solid rgba(34,211,238,.45);color:#e6eefc;font:600 15px 'Microsoft YaHei',sans-serif;letter-spacing:.4px;box-shadow:0 10px 30px rgba(0,0,0,.45);transition:opacity .25s;pointer-events:none;white-space:nowrap";
      document.body.appendChild(el);
    }
    el.textContent = text;
    el.style.opacity = show ? "1" : "0";
  }, { text, show });
}

async function waitCharts(page) {
  await page.waitForFunction(() => document.querySelectorAll("canvas").length >= 5, { timeout: 15000 }).catch(() => {});
  await sleep(2400);
}

async function flow(page, opts) {
  const { pause = 0, shots = null, caps = false } = opts;
  // 1) 总览
  await page.goto(URL, { waitUntil: "networkidle" });
  await waitCharts(page);
  if (caps) await caption(page, "① 总览仪表盘：数据集分布 · 模型对比 · 混淆矩阵 · 优化收敛曲线");
  await sleep(pause * 2.6);
  if (shots) await page.screenshot({ path: path.join(shots, "fig-ui-overview.png") });
  // 向下滚动展示特征重要度与超参数
  await page.evaluate(() => window.scrollTo({ top: 760, behavior: "smooth" }));
  await sleep(pause * 1.9);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "smooth" }));
  await sleep(pause * 0.8);

  // 2) 实时检测
  await page.click('nav.tabs button[data-page="detect"]');
  await sleep(600 + pause * 0.6);
  if (caps) await caption(page, "② 实时流量检测：填入 DoS 攻击样本的 41 维连接特征");
  await page.click('button[data-fill="DoS"]');
  await sleep(800 + pause * 1.0);
  await page.click("#btn-predict");
  await sleep(1600 + pause * 1.2);
  if (caps) await caption(page, "③ 检测结果：DoS · 拒绝服务攻击，置信度与 TreeSHAP 特征贡献");
  if (shots) await page.screenshot({ path: path.join(shots, "fig-ui-detect.png") });
  await sleep(pause * 2.6);

  // 3) 批量检测
  await page.click('nav.tabs button[data-page="batch"]');
  await sleep(600 + pause * 0.5);
  if (caps) await caption(page, "④ 批量检测：载入 KDDTest+ 抽样 300 条并一键分析");
  await page.click("#btn-load-test");
  await sleep(700 + pause * 0.6);
  await page.click("#btn-batch-run");
  await sleep(2400 + pause * 1.2);
  if (shots) await page.screenshot({ path: path.join(shots, "fig-ui-batch.png") });
  await page.evaluate(() => window.scrollTo({ top: 620, behavior: "smooth" }));
  await sleep(pause * 1.8);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "smooth" }));

  // 4) 优化与对比
  await page.click('nav.tabs button[data-page="opt"]');
  await sleep(1500 + pause * 0.6);
  if (caps) await caption(page, "⑤ 优化过程与对比：五种群智能算法收敛曲线 · 消融实验 · 特征选择");
  if (shots) await page.screenshot({ path: path.join(shots, "fig-ui-opt.png") });
  await sleep(pause * 2.6);

  // 5) 关于
  await page.click('nav.tabs button[data-page="about"]');
  await sleep(1200 + pause * 0.8);
  if (caps) await caption(page, "SentinelAI · MISSA 联合优化 LightGBM · 特征选择 + 超参数 + 可解释检测");
  await sleep(pause * 1.6);
}

(async () => {
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  if (mode === "shots") {
    const shotsDir = path.join(BASE, "paper_assets", "figs");
    fs.mkdirSync(shotsDir, { recursive: true });
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1.5 });
    const page = await ctx.newPage();
    await flow(page, { pause: 0, shots: shotsDir });
    await ctx.close();
    console.log("screenshots saved");
  } else {
    const vidDir = path.join(BASE, "tools", "videos");
    fs.mkdirSync(vidDir, { recursive: true });
    const ctx = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      recordVideo: { dir: vidDir, size: { width: 1440, height: 900 } },
    });
    const page = await ctx.newPage();
    await flow(page, { pause: 2.2, caps: true });
    const v = page.video();
    await ctx.close();
    const p = await v.path();
    const dst = path.join(vidDir, "demo.webm");
    fs.copyFileSync(p, dst);
    console.log("video saved:", dst);
  }
  await browser.close();
})();
