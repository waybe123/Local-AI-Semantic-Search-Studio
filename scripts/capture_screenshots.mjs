/**
 * Automated screenshot capture for Local AI Semantic Search Studio using Chrome CDP.
 * Waits for populated API state and visible search grids before capturing.
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const CHROME = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const BASE_URL = process.env.LSSS_URL || "http://127.0.0.1:8420";
const OUT_DIR = path.resolve("assets", "screenshots");
fs.mkdirSync(OUT_DIR, { recursive: true });

async function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function getWsUrl() {
  for (let i = 0; i < 30; i++) {
    try {
      const res = await fetch("http://127.0.0.1:9230/json/list");
      const tabs = await res.json();
      const page = tabs.find((t) => t.type === "page");
      if (page?.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
    } catch {
      // wait
    }
    await sleep(300);
  }
  throw new Error("Could not connect to Chrome CDP");
}

class CDP {
  constructor(url) {
    this.ws = new WebSocket(url);
    this.id = 0;
    this.pending = new Map();
    this.ready = new Promise((res, rej) => {
      this.ws.onopen = res;
      this.ws.onerror = rej;
    });
    this.ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      }
    };
  }
  async send(method, params = {}) {
    await this.ready;
    const id = ++this.id;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async evalJS(expression) {
    const r = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    return r?.result?.value;
  }
  async waitForSelector(selector, timeoutMs = 15000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const found = await this.evalJS(`!!document.querySelector(${JSON.stringify(selector)})`);
      if (found) return true;
      await sleep(250);
    }
    return false;
  }
  async shot(filename) {
    const { data } = await this.send("Page.captureScreenshot", { format: "png" });
    const out = path.join(OUT_DIR, filename);
    fs.writeFileSync(out, Buffer.from(data, "base64"));
    console.log("Captured:", out);
  }
  close() {
    this.ws.close();
  }
}

async function clickButtonByText(cdp, text) {
  await cdp.evalJS(`(() => {
    const btns = Array.from(document.querySelectorAll('button'));
    const target = btns.find(b => b.textContent && b.textContent.includes(${JSON.stringify(text)}));
    if (target) target.click();
    return !!target;
  })()`);
}

async function main() {
  const userDataDir = fs.mkdtempSync(path.join(process.env.TEMP || ".", "lsss-chrome-"));
  const proc = spawn(
    CHROME,
    [
      "--headless=new",
      "--disable-gpu",
      "--remote-debugging-port=9230",
      `--user-data-dir=${userDataDir}`,
      "--window-size=1440,920",
      BASE_URL,
    ],
    { stdio: "ignore" }
  );

  try {
    const wsUrl = await getWsUrl();
    const cdp = new CDP(wsUrl);
    await cdp.send("Page.enable");
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 1440,
      height: 920,
      deviceScaleFactor: 1,
      mobile: false,
    });

    // Wait for hardware & collections table to load on Dashboard
    await cdp.waitForSelector("table.data-table", 15000);
    await sleep(600);
    await cdp.shot("01_dashboard.png");

    // Semantic Image Search -> click Search Images and wait for .image-grid
    await clickButtonByText(cdp, "Semantic Image Search");
    await sleep(600);
    await clickButtonByText(cdp, "Search Images");
    await cdp.waitForSelector(".image-grid .image-card", 20000);
    await sleep(800);
    await cdp.shot("02_semantic_image_search.png");

    // Document Search -> click Search Docs and wait for excerpts
    await clickButtonByText(cdp, "Document Search");
    await sleep(600);
    await clickButtonByText(cdp, "Search Docs");
    await cdp.waitForSelector(".page-content .badge-emerald", 20000);
    await sleep(800);
    await cdp.shot("03_document_search.png");

    // Collection Explorer -> click first image card similar button for populated suggestions
    await clickButtonByText(cdp, "Collection Explorer");
    await cdp.waitForSelector(".image-grid .image-card", 12000);
    await sleep(600);
    await cdp.evalJS(`(() => {
      const btn = document.querySelector('.image-grid .image-card button[title="Find similar images"]');
      if (btn) btn.click();
    })()`);
    await sleep(1000);
    await cdp.shot("04_collection_explorer.png");

    // Duplicate Finder
    await clickButtonByText(cdp, "Duplicate Finder");
    await sleep(600);
    await clickButtonByText(cdp, "Scan Collection");
    await cdp.waitForSelector(".kpi-grid", 12000);
    await sleep(800);
    await cdp.shot("05_duplicate_finder.png");

    // Evaluation Studio
    await clickButtonByText(cdp, "Evaluation Studio");
    await cdp.waitForSelector("table.data-table", 12000);
    await sleep(800);
    await cdp.shot("06_evaluation_studio.png");

    cdp.close();
  } finally {
    proc.kill();
    await sleep(400);
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
    } catch {
      // ignore Windows Chrome temp lock
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
