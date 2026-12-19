import assert from "node:assert/strict";
import http from "node:http";
import { readFile } from "node:fs/promises";
import { chromium } from "playwright";

const html = await readFile(new URL("../index.html", import.meta.url), "utf8");
const server = http.createServer((_request, response) => {
  response.writeHead(200, { "content-type": "text/html; charset=utf-8" });
  response.end(html);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));

let browser;
try {
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));

  await page.goto(`http://127.0.0.1:${server.address().port}`);
  const canvas = page.locator("#poster");
  await assert.doesNotReject(async () => {
    await page.waitForFunction(() => {
      const element = document.querySelector("#poster");
      return element instanceof HTMLCanvasElement && element.width === 1080 && element.height === 1350;
    });
  });
  assert.equal(await canvas.getAttribute("role"), "img");
  assert.match(await page.locator("#studioStatus").innerText(), /Ready/);

  await page.locator("#headline").fill("AUTOMATION THAT WORKS");
  await page.locator("#format").selectOption("1920,1080");
  await page.waitForFunction(() => {
    const element = document.querySelector("#poster");
    return element.width === 1920 && element.height === 1080;
  });
  await page.locator("#render").click();
  assert.match(await page.locator("#studioStatus").innerText(), /refreshed/);

  await page.locator("#removeBackground").click();
  assert.match(await page.locator("#studioStatus").innerText(), /Template removed/);
  await page.locator("#removeLogo").click();
  assert.match(await page.locator("#studioStatus").innerText(), /Logo removed/);

  const downloadPromise = page.waitForEvent("download");
  await page.locator("#download").click();
  const download = await downloadPromise;
  assert.equal(download.suggestedFilename(), "synvoraith-poster.png");
  assert.deepEqual(pageErrors, [], "Browser runtime should not emit uncaught page errors");

  console.log("Poster Studio browser smoke test passed: initial render, text input, format resize, template/logo reset, and PNG export.");
} finally {
  if (browser) await browser.close();
  await new Promise((resolve) => server.close(resolve));
}
