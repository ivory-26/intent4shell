import { expect, test } from "@playwright/test";

async function mockTriageRoutes(page: import("@playwright/test").Page) {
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

  await page.route("**/v1/policy*", async (route) => {
    const policyRes = await page.request.get("/contracts/routing_policy.json");
    const policy = await policyRes.json();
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

  await page.route("**/v1/route", async (route) => {
    const body = (await route.request().postDataJSON()) as { text?: string };
    const isOos = /pizza|weather/i.test(body.text ?? "");
    const sampleRes = await page.request.get("/contracts/route_response.sample.json");
    const sample = await sampleRes.json();
    const payload = isOos
      ? {
          ...sample,
          request_id: "req_9999aaaabbbbcccc",
          predicted_intent: "age_limit",
          confidence: 0.19,
          action: "HUMAN_ESCALATE",
          review_recommendation: "HUMAN_ESCALATE",
          needs_review: true,
          risk_tier: "HIGH",
          signals: {
            ...sample.signals,
            p1: 0.19,
            p2: 0.14,
            margin: 0.05,
            entropy_norm: 0.89,
            energy_score: -2.4,
            oos_flagged: true,
            cross_queue_conflict: false,
          },
          reason_codes: ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"],
        }
      : {
          ...sample,
          signals: { ...sample.signals, energy_score: -8.6, oos_flagged: false },
        };
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(payload),
    });
  });

  await page.route("**/v1/compare", async (route) => {
    const sampleRes = await page.request.get("/contracts/compare_response.sample.json");
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: await sampleRes.text(),
    });
  });

  await page.route("**/v1/feedback/stats", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        total_predictions: 1,
        total_feedback: 0,
        confirms: 0,
        overrides: 0,
        confirmation_rate: 0,
        override_rate: 0,
        by_predicted_intent: {},
        updated_at: "2026-12-24T00:00:00Z",
      }),
    });
  });
}

test.describe("Triage Hero tab", () => {
  test("desktop 1440x900: in-domain, OOD early-exit spur, Compare Baseline diff, and Layer 2 audit with zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockTriageRoutes(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#triage");

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(page.getByRole("heading", { name: "Customer Support Chat" })).toBeVisible();
    await expect(page.getByText("IntentFit Triage Inspector")).toBeVisible();
    await expect(page.getByText("Live Pipeline Preview")).toBeVisible();

    await page.getByRole("radio", { name: /clear transfer delay/i }).click();
    await expect(page.getByText("Decision Signals")).toBeVisible();
    await expect(page.getByText(/Banking Support/i).first()).toBeVisible();
    await page.getByRole("button", { name: /inspect contract & trace/i }).click();
    await expect(page.getByText("AUTO_ROUTE_GATES_PASSED")).toBeVisible();

    await page.getByRole("button", { name: "Scenarios" }).click();
    await page.getByRole("radio", { name: /out of scope/i }).click();
    await expect(page.getByTestId("oos-early-exit-spur")).toBeVisible();

    // Multi-turn switch back to Turn #1 inspects its verdict and trace cleanly.
    await page.getByRole("button", { name: /Turn #1/i }).click();
    await expect(page.getByText("Decision Signals")).toBeVisible();
    await page.getByRole("button", { name: /Turn #2/i }).click();
    await expect(page.getByTestId("oos-early-exit-spur")).toBeVisible();

    await page.getByRole("radio", { name: /baseline \(rung 0, temp-calibrated\)/i }).click();
    await expect(page.getByText("temperature-calibrated (Rung 0)")).toBeVisible();
    await expect(page.getByText("calibrated (T fit on OOF)")).toBeVisible();

    expect(errors).toEqual([]);
  });

  test("desktop 1440x900 dark: renders single h1, routes preset, zero overflow, zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockTriageRoutes(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#triage");
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);

    await expect(page.locator("h1")).toHaveCount(1);
    await page.getByRole("radio", { name: /clear transfer delay/i }).click();
    await page.getByRole("button", { name: /inspect contract & trace/i }).click();
    await expect(page.getByText("AUTO_ROUTE_GATES_PASSED")).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });

  test("mobile 360x800 dark: zero horizontal overflow and single h1 on #triage", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockTriageRoutes(page);
    await page.setViewportSize({ width: 360, height: 800 });
    await page.goto("/#triage");
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);

    await expect(page.locator("h1")).toHaveCount(1);
    await page.getByRole("radio", { name: /clear transfer delay/i }).click();
    await page.getByRole("button", { name: /inspect contract & trace/i }).click();
    await expect(page.getByText("AUTO_ROUTE_GATES_PASSED")).toBeVisible();

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });
});
