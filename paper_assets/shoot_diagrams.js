// 将 diagrams.html 中的各图截图为高清 PNG（2x）
const { chromium } = require("playwright");
const path = require("path");
const fs = require("fs");

(async () => {
  const dir = __dirname;
  const out = path.join(dir, "figs");
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ channel: "msedge", headless: true });
  const page = await browser.newPage({ viewport: { width: 1460, height: 1000 }, deviceScaleFactor: 2 });
  await page.goto("file:///" + path.join(dir, "diagrams.html").replace(/\\/g, "/"));
  await page.waitForTimeout(400);
  for (const id of ["fig-framework", "fig-flowchart", "fig-arch"]) {
    const el = await page.$("#" + id);
    await el.screenshot({ path: path.join(out, id + ".png") });
    console.log("saved", id);
  }
  await browser.close();
})();
