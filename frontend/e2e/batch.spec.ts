import { expect, test } from "@playwright/test";

async function mockBatchRoutes(page: import("@playwright/test").Page) {
  await page.route("**/healthz", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        status: "ok",
        commit_sha: "0123456789",
        contract_version: "1.1.0",
      }),
    });
  });

  await page.route("**/v1/reports/event_input_summary", async (route) => {
    const res = await page.request.get("/contracts/event_input_summary.mock.json");
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: await res.text(),
    });
  });

  await page.route("**/v1/route/batch", async (route) => {
    const body = (await route.request().postDataJSON()) as {
      items: { id: string; text: string; label?: string }[];
      model?: string;
    };
    const sampleRes = await page.request.get("/contracts/route_response.sample.json");
    const sample = await sampleRes.json();

    const results = body.items.map((item, idx) => {
      const isEscalate = /stolen|movie|unrecognised/i.test(item.text);
      const action = isEscalate
        ? "HUMAN_ESCALATE"
        : idx % 3 === 1
          ? "AGENT_ASSIST"
          : "AUTO_ROUTE";
      const risk_tier = isEscalate ? "HIGH" : "MEDIUM";
      return {
        id: item.id,
        ok: true,
        label: item.label ?? null,
        label_valid: item.label ? item.label !== "not_a_real_intent" : undefined,
        label_match: null,
        prediction: {
          ...sample,
          request_id: `req_${String(idx + 1).padStart(16, "0")}`,
          model: body.model ?? "tuned",
          action,
          review_recommendation: action,
          needs_review: action !== "AUTO_ROUTE",
          risk_tier,
          signals: {
            ...sample.signals,
            oos_flagged: /movie/i.test(item.text),
            cross_queue_conflict: /stolen/i.test(item.text),
          },
          reason_codes: isEscalate
            ? ["HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK"]
            : ["AUTO_ROUTE_GATES_PASSED"],
        },
      };
    });

    const actions = { AUTO_ROUTE: 0, AGENT_ASSIST: 0, HUMAN_ESCALATE: 0 };
    const tiers = { HIGH: 0, MEDIUM: 0, LOW: 0 };
    const queues: Record<string, number> = {};
    for (const r of results) {
      actions[r.prediction.action as keyof typeof actions] += 1;
      tiers[r.prediction.risk_tier as keyof typeof tiers] += 1;
      queues[r.prediction.queue.id] = (queues[r.prediction.queue.id] ?? 0) + 1;
    }

    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        results,
        summary: {
          n: results.length,
          ok: results.length,
          errors: 0,
          actions,
          tiers,
          queues,
          scored: null,
        },
        request_id: "req_0123456789abcdef",
        model: body.model ?? "tuned",
        contract_version: "1.1.0",
      }),
    });
  });
}

test.describe("Batch tab E2E", () => {
  test("desktop 1440x900 light: load sample, run batch, filter HUMAN_ESCALATE, expand row, zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockBatchRoutes(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#batch");

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(
      page.getByRole("heading", { name: "Batch Routing Ledger" }),
    ).toBeVisible();

    await page.getByRole("button", { name: /load sample batch/i }).click();
    await page.getByRole("button", { name: /run batch/i }).click();

    await expect(
      page.getByRole("region", { name: /batch routing summary/i }),
    ).toBeVisible();
    await expect(page.getByRole("region", { name: /routing ledger/i })).toBeVisible();

    await page.getByRole("button", { name: "HUMAN_ESCALATE" }).click();
    const expandButtons = page.getByRole("button", { name: /expand row/i });
    await expect(expandButtons.first()).toBeVisible();
    await expandButtons.first().click();
    await expect(page.getByText("Top-3 Probabilities")).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });

  test("desktop 1440x900 dark: renders single h1, runs sample batch, zero overflow, zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockBatchRoutes(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#batch");
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);

    await expect(page.locator("h1")).toHaveCount(1);
    await page.getByRole("button", { name: /load sample batch/i }).click();
    await page.getByRole("button", { name: /run batch/i }).click();
    await expect(
      page.getByRole("region", { name: /batch routing summary/i }),
    ).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });

  test("mobile 360x800 dark: zero horizontal page overflow and single h1", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockBatchRoutes(page);
    await page.setViewportSize({ width: 360, height: 800 });
    await page.goto("/#batch");
    await page.evaluate(() => {
      document.documentElement.classList.add("dark");
    });

    await expect(page.locator("h1")).toHaveCount(1);
    await page.getByRole("button", { name: /load sample batch/i }).click();
    await page.getByRole("button", { name: /run batch/i }).click();
    await expect(
      page.getByRole("region", { name: /batch routing summary/i }),
    ).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });
});
