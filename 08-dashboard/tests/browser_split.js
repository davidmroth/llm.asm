const { chromium } = require("playwright");

const BASE = "http://127.0.0.1:18081";

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });

  await page.goto(`${BASE}/dashboard`, { waitUntil: "networkidle" });
  await page.getByRole("heading", { name: "Inference health" }).waitFor();
  await page.locator("#status").filter({ hasText: "Ready" }).waitFor();

  await page.goto(`${BASE}/dashboard/requests`, { waitUntil: "networkidle" });
  await page.getByRole("heading", { name: "Recent requests" }).waitFor();
  await page.locator("#rows tr").first().waitFor();
  const rows = await page.locator("#rows tr").count();
  if (rows < 1) {
    throw new Error(`expected at least one request row, got ${rows}`);
  }

  await page.goto(`${BASE}/dashboard/model`, { waitUntil: "networkidle" });
  await page.getByRole("heading", { name: "Inside the model" }).waitFor();

  await page.goto(`${BASE}/dashboard/scorecard`, { waitUntil: "networkidle" });
  await page.locator("#suite-select").waitFor();
  await page.locator("#detail-suite-name").waitFor();
  const suiteName = await page.locator("#detail-suite-name").innerText();
  if (!suiteName.trim()) {
    throw new Error("scorecard suite heading was empty");
  }

  await browser.close();
  console.log("BROWSER SPLIT OK");
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
