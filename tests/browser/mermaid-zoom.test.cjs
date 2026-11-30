#!/usr/bin/env node
const { execFileSync } = require("node:child_process");
const { mkdtempSync, writeFileSync, rmSync } = require("node:fs");
const { tmpdir } = require("node:os");
const { join } = require("node:path");

const root = join(__dirname, "../..");
const script = join(root, "docs/assets/mermaid-zoom.js");
const css = join(root, "docs/assets/mermaid-zoom.css");
const dir = mkdtempSync(join(tmpdir(), "mltreelib-mermaid-zoom-"));
const page = join(dir, "test.html");

const svg = () => '<svg viewBox="0 0 320 180" role="img" aria-label="Example diagram"><rect width="320" height="180"></rect></svg>';
writeFileSync(page, `<!doctype html>
<html><head><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="stylesheet" href="file://${css.replaceAll("\\", "/")}"></head><body>
<pre class="mermaid">${svg()}</pre>
<script>
  const subscriptions = [];
  window.document$ = { subscribe(fn) { subscriptions.push(fn); } };
</script>
<script src="${script.replaceAll("\\", "/")}"></script>
<script>
  const results = [];
  const ready = new Promise((resolve) => {
    if (document.readyState === "complete") resolve();
    else document.addEventListener("DOMContentLoaded", resolve, { once: true });
  });
  const wait = () => new Promise((resolve) => setTimeout(resolve, 0));
  const check = (name, value) => results.push(name + ":" + (value ? "ok" : "fail"));
  async function run() {
    const first = document.querySelector(".mermaid");
    await ready;
    await wait();
    const trigger = first.querySelector(".mermaid-zoom-trigger");
    const originalSvg = first.querySelector("svg");
    const originalMarkup = originalSvg.outerHTML;
    check("initial-control", !!trigger);
    check("single-initial-control", first.querySelectorAll(".mermaid-zoom-trigger").length === 1);

    trigger.click();
    const dialog = document.querySelector(".mermaid-zoom-dialog");
    const viewport = dialog.querySelector(".mermaid-zoom-viewport");
    const moved = viewport.querySelector("svg");
    check("opens-dialog", dialog.open);
    check("reuses-svg", moved && moved.parentNode === viewport);
    check("renders-initial-transform", moved.transform.baseVal.numberOfItems > 0);
    check("mobile-flex-layout", getComputedStyle(dialog).display === "flex" && getComputedStyle(dialog).flexDirection === "column" && getComputedStyle(viewport).flexGrow === "1");
    const beforeZoom = moved.getAttribute("transform");
    const beforeZoomRect = moved.getBoundingClientRect();
    dialog.querySelector('[data-mermaid-action="zoom-in"]').click();
    check("zoom-in", moved.getAttribute("transform") !== beforeZoom);
    check("zoom-in-renders", moved.transform.baseVal.numberOfItems > 0 && moved.getBoundingClientRect().width > beforeZoomRect.width);
    dialog.querySelector('[data-mermaid-action="reset"]').click();
    check("reset", moved.getAttribute("transform").includes("scale(1)"));
    for (let i = 0; i < 30; i += 1) dialog.querySelector('[data-mermaid-action="zoom-out"]').click();
    check("zoom-min", moved.getAttribute("transform").includes("scale(0.1)"));
    for (let i = 0; i < 60; i += 1) dialog.querySelector('[data-mermaid-action="zoom-in"]').click();
    check("zoom-max", moved.getAttribute("transform").includes("scale(8)"));
    dialog.querySelector('[data-mermaid-action="fit"]').click();
    check("fit", moved.getAttribute("transform").includes("scale("));
    dialog.querySelector('[data-mermaid-action="reset"]').click();
    const wheel = new WheelEvent("wheel", { bubbles: true, cancelable: true, deltaY: -1, clientX: 24, clientY: 28 });
    viewport.dispatchEvent(wheel);
    check("wheel-zoom", wheel.defaultPrevented && moved.getAttribute("transform").includes("scale(1.1)"));
    dialog.querySelector('[data-mermaid-action="reset"]').click();
    viewport.focus();
    const arrow = new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true });
    viewport.dispatchEvent(arrow);
    check("keyboard-pan", arrow.defaultPrevented && moved.getAttribute("transform").includes("translate(32, 0)"));

    dialog.querySelector('[data-mermaid-action="reset"]').click();
    const beforePanMatrix = moved.getScreenCTM();
    viewport.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, pointerId: 1, clientX: 20, clientY: 20 }));
    viewport.dispatchEvent(new PointerEvent("pointermove", { bubbles: true, pointerId: 1, clientX: 50, clientY: 60 }));
    viewport.dispatchEvent(new PointerEvent("pointerup", { bubbles: true, pointerId: 1, clientX: 50, clientY: 60 }));
    check("pointer-pan", moved.getAttribute("transform").includes("translate(30, 40)"));
    const afterPanMatrix = moved.getScreenCTM();
    check("pointer-pan-renders", beforePanMatrix && afterPanMatrix && (beforePanMatrix.e !== afterPanMatrix.e || beforePanMatrix.f !== afterPanMatrix.f));

    dialog.querySelector('[data-mermaid-action="close"]').click();
    check("close-restores-svg", moved.parentNode === first);
    const restoredMarkup = originalSvg.outerHTML;
    check("exact-svg-restoration", restoredMarkup === originalMarkup);
    check("focus-returns", document.activeElement === trigger);
    trigger.click();
    dialog.dispatchEvent(new KeyboardEvent("cancel", { bubbles: true, cancelable: true }));
    check("escape-closes", !dialog.open);

    const delayed = document.createElement("pre");
    delayed.className = "mermaid";
    document.body.append(delayed);
    await wait();
    delayed.innerHTML = ${JSON.stringify(svg())};
    await wait();
    check("delayed-render", !!delayed.querySelector(".mermaid-zoom-trigger"));

    subscriptions.forEach((notify) => notify());
    subscriptions.forEach((notify) => notify());
    check("repeat-init-no-duplicates", first.querySelectorAll(".mermaid-zoom-trigger").length === 1 && delayed.querySelectorAll(".mermaid-zoom-trigger").length === 1);

    const delayedTrigger = delayed.querySelector(".mermaid-zoom-trigger");
    delayedTrigger.click();
    delayed.remove();
    subscriptions.forEach((notify) => notify());
    await wait();
    check("navigation-closes-detached", !dialog.open);
    check("navigation-clears-active", window.__mltreelibMermaidZoom.active === null && viewport.childElementCount === 0);
    document.title = results.join(",");
  }
  run().catch((error) => { document.title = "error:" + error.stack; });
</script>
</body></html>`);

let keepScratch = false;
try {
  const browser = process.env.MLTREELIB_CHROMIUM;
  if (!browser) {
    console.error("BROWSER_UNAVAILABLE: MLTREELIB_CHROMIUM was not supplied");
    process.exitCode = 77;
    return;
  }
  let output;
  try {
    output = execFileSync(browser, [
      "--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
      "--allow-file-access-from-files", `--user-data-dir=${join(dir, "profile")}`,
      "--window-size=390,844",
      "--virtual-time-budget=3000", "--dump-dom", `file://${page}`,
    ], { encoding: "utf8", timeout: 30000, maxBuffer: 4 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"] });
  } catch (error) {
    keepScratch = true;
    const stderr = error.stderr ? String(error.stderr).slice(-2000) : "";
    const startupFailure = error.signal || error.status === 133 || error.status === 46 || error.code === "ENOENT" || error.code === "EACCES";
    console.error(`${startupFailure ? "BROWSER_UNAVAILABLE" : "BROWSER_FAILED"}: ${error.message}${stderr ? `\n${stderr}` : ""}`);
    process.exitCode = startupFailure ? 77 : 1;
    return;
  }
  const match = output.match(/<title>([^<]*)<\/title>/);
  const result = match && match[1];
  writeFileSync(join(dir, "output.html"), output);
  if (!result || result.startsWith("error:") || result.split(",").some((item) => !item.endsWith(":ok"))) {
    keepScratch = true;
    console.error(`${result || "browser did not report results"}\nBROWSER_SCRATCH: ${dir}\nBROWSER_OUTPUT_TAIL: ${output.slice(-4000)}`);
    process.exitCode = 1;
  } else {
    console.log(result);
  }
} finally {
  if (!keepScratch) rmSync(dir, { recursive: true, force: true });
}
