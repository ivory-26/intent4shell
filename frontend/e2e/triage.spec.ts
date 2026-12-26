import { expect, test } from "@playwright/test";

async function mockTriageRoutes(page: import("@playwright/test").Page) {
  await page.route("**/healthz", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ status: "ok", commit_sha: "0123456789", contract_version: "1.1.0" }),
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
            p1: 0.19, p2: 0.14, margin: 0.05, entropy_norm: 0.89,
            energy_score: -2.4, oos_flagged: true, cross_queue_conflict: false,
          },
          reason_codes: ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"],
        }
      : { ...sample, signals: { ...sample.signals, energy_score: -8.6, oos_flagged: false } };
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(payload) });
  });

  await page.route("**/v1/compare", async (route) => {
    const sampleRes = await page.request.get("/contracts/compare_response.sample.json");
    await route.fulfill({ status: 200, contentType: "application/json", body: await sampleRes.text() });
  });

  await page.route("**/v1/feedback/stats", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        total_predictions: 1, total_feedback: 0, confirms: 0, overrides: 0,
        confirmation_rate: 0, override_rate: 0, by_predicted_intent: {},
        updated_at: "2026-12-26T00:00:00Z",
      }),
    });
  });
}

test.describe("Separate Chat and Triage tabs", () => {
  test("desktop 1440x900 light: Chat -> unread badge -> Triage multi-turn & Compare Baseline with zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => { if (msg.type() === "error") errors.push(msg.text()); });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockTriageRoutes(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#chat");

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(page.getByRole("heading", { name: "Banking Support" })).toBeVisible();
    await expect(page.getByText("IntentFit Triage Inspector")).toHaveCount(0);
    await expect(page.getByText(/Demo only — do not paste real personal data/i)).toHaveCount(1);
    await expect(page.getByText("Common questions")).toHaveCount(0);
    await expect(page.getByText("Guided Scenarios")).toHaveCount(0);

    const composer = page.getByLabel("Your message");
    await composer.fill("I sent £200 yesterday and my sister still has not received it.");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(page.getByTestId("triage-unread-badge")).toHaveText("(1)");

    await composer.fill("Can you recommend a pizza place and the weather tomorrow?");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(page.getByTestId("triage-unread-badge")).toHaveText("(2)");

    await page.getByRole("tab", { name: /triage/i }).click();
    await expect(page).toHaveURL(/#triage$/);
    await expect(page.getByTestId("triage-unread-badge")).toHaveCount(0);
    await expect(page.getByRole("heading", { name: "IntentFit Triage Inspector" })).toBeVisible();
    await expect(page.getByText("Guided Scenarios")).toBeVisible();
    await expect(page.getByRole("radio", { name: /clear transfer delay/i })).toBeVisible();
    await expect(page.getByTestId("oos-early-exit-spur")).toBeVisible();
    await expect(page.getByLabel("Your message")).toHaveCount(0);

    await page.getByRole("button", { name: /Turn #1/i }).click();
    await expect(page.getByText("Decision Signals")).toBeVisible();
    await expect(page.getByText(/Predicted Intent:/i)).toBeVisible();
    await expect(page.getByText(/Handling Source: onnx_local/i)).toBeVisible();
    await page.getByRole("button", { name: /inspect contract & trace/i }).click();
    await expect(page.getByText("AUTO_ROUTE_GATES_PASSED", { exact: true })).toBeVisible();

    await page.getByRole("radio", { name: /vanilla fine-tune/i }).click();
    await expect(page.getByText("raw softmax (uncalibrated)")).toBeVisible();
    await expect(page.getByText("calibrated (T fit on OOF)")).toBeVisible();

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });

  test("desktop 1440x900 dark: Chat and Triage render cleanly with zero overflow and zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => { if (msg.type() === "error") errors.push(msg.text()); });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockTriageRoutes(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#chat");
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);
    await expect(page.locator("h1")).toHaveCount(1);

    await page.getByLabel("Your message").fill("I sent £200 yesterday and it has not arrived.");
    await page.getByRole("button", { name: "Send" }).click();
    await expect(page.getByTestId("triage-unread-badge")).toHaveText("(1)");
    await page.getByRole("tab", { name: /triage/i }).click();
    await expect(page.getByText("Decision Signals")).toBeVisible();

    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });

  test("mobile 360x800 dark: zero horizontal overflow and single h1 across Chat and Triage", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => { if (msg.type() === "error") errors.push(msg.text()); });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockTriageRoutes(page);
    await page.setViewportSize({ width: 360, height: 800 });
    await page.goto("/#chat");
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);
    await expect(page.locator("h1")).toHaveCount(1);

    const chatOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(chatOverflow).toBe(false);

    await page.getByLabel("Your message").fill("I sent £200 yesterday and it has not arrived.");
    await page.getByRole("button", { name: "Send" }).click();
    await page.getByRole("tab", { name: /triage/i }).click();
    await expect(page.getByText("Decision Signals")).toBeVisible();

    const triageOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(triageOverflow).toBe(false);
    expect(errors).toEqual([]);
  });
});
