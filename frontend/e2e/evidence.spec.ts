import { expect, test } from "@playwright/test";

test.describe("Evidence & Scale tab E2E", () => {
  test("desktop 1440x900 light: renders panels, updates volume calculator, zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await page.route("**/healthz", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ status: "ok", contract_version: "1.1.0" }),
      });
    });

    await page.route("**/v1/policy*", async (route) => {
      const res = await page.request.get("/contracts/routing_policy.json");
      const policy = await res.json();
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          model: "tuned",
          base_version: policy.model_version,
          overlay_version: "base",
          policy_overridden: false,
          policy,
        }),
      });
    });

    const reportMap: Record<string, string> = {
      eval_summary: "/contracts/eval_summary.mock.json",
      ablation_table: "/contracts/ablation_table.mock.json",
      training_log: "/contracts/training_log.mock.json",
      augmentation_report: "/contracts/augmentation_report.mock.json",
      error_taxonomy: "/contracts/error_taxonomy.mock.json",
      k6_summary: "/contracts/k6_summary.mock.json",
      validation_logits: "/contracts/validation_logits.mock.json",
      event_input_summary: "/contracts/event_input_summary.mock.json",
    };

    await page.route("**/v1/reports/*", async (route) => {
      const name = route.request().url().split("/v1/reports/")[1]?.split("?")[0] ?? "";
      const target = reportMap[name];
      if (!target) {
        await route.fulfill({ status: 404, contentType: "application/json", body: "{}" });
        return;
      }
      const res = await page.request.get(target);
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: await res.text(),
      });
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#evidence");

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(
      page.getByRole("heading", { name: "Evidence & Scale" }),
    ).toBeVisible();
    await expect(
      page.getByRole("region", { name: /headline evaluation kpis/i }),
    ).toBeVisible();
    await expect(
      page.getByRole("region", { name: /volume scaling calculator/i }),
    ).toBeVisible();
    await expect(page.getByText(/Split:\s*val\s*\(n=1\)/i)).toBeVisible();

    const slider = page.getByLabel(/daily volume/i);
    await slider.fill("300000");
    await expect(page.getByText("300,000 msgs/day")).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });

  test("mobile 360x800 dark: zero horizontal overflow and single h1", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await page.route("**/healthz", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ status: "ok", contract_version: "1.1.0" }),
      });
    });

    await page.route("**/v1/policy*", async (route) => {
      const res = await page.request.get("/contracts/routing_policy.json");
      const policy = await res.json();
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          model: "tuned",
          base_version: policy.model_version,
          overlay_version: "base",
          policy_overridden: false,
          policy,
        }),
      });
    });

    await page.route("**/v1/reports/*", async (route) => {
      const name = route.request().url().split("/v1/reports/")[1]?.split("?")[0] ?? "";
      const res = await page.request.get(`/contracts/${name}.mock.json`);
      await route.fulfill({
        status: res.ok() ? 200 : 404,
        contentType: "application/json",
        body: res.ok() ? await res.text() : "{}",
      });
    });

    await page.setViewportSize({ width: 360, height: 800 });
    await page.goto("/#evidence");
    await page.evaluate(() => {
      document.documentElement.classList.add("dark");
    });

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(
      page.getByRole("region", { name: /headline evaluation kpis/i }),
    ).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });
});
