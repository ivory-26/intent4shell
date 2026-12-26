import { expect, test } from "@playwright/test";

async function mockHealthz(page: import("@playwright/test").Page) {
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
}

test.describe("Landing & Overview page", () => {
  test("desktop 1440x900: renders single h1, dynamic contract specs, gate inspection, routing, and theme toggle with zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockHealthz(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(page.getByRole("navigation", { name: /primary views/i })).toHaveCount(0);
    await expect(page.getByText(/Demo only — do not paste real personal data/i)).toHaveCount(0);
    await expect(page.getByTestId("spec-intent-count")).toHaveText("77");
    await expect(page.getByTestId("spec-queue-count")).toHaveText("8");
    await expect(page.getByTestId("spec-gate-count")).toHaveText("3");
    await expect(page.getByTestId("spec-energy-threshold")).toHaveText("> -6.0");

    // Interactive gate inspection
    await page.getByRole("button", { name: /G2.*Cross-Queue Conflict/i }).click();
    await expect(page.getByTestId("schematic-detail")).toContainText(
      "margin (p1 - p2) <= 0.10",
    );

    // Light -> Dark toggle
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);
    await page.getByRole("button", { name: /switch to light mode/i }).click();
    await expect(page.locator("html")).not.toHaveClass(/dark/);

    // Open Console -> #chat (privacy notice present under composer; operator footer hidden)
    await page.getByRole("link", { name: /open console/i }).click();
    await expect(page).toHaveURL(/#chat$/);
    await expect(page.locator("h1")).toHaveCount(1);
    await expect(page.getByRole("navigation", { name: /primary views/i })).toBeVisible();
    await expect(page.getByRole("tab", { name: "Overview" })).toHaveCount(0);
    await expect(page.getByText(/Demo only — do not paste real personal data/i)).toHaveCount(1);

    // Operator tab (#triage) restores privacy notice, Commit, and Artifact provenance
    await page.getByRole("tab", { name: "Triage" }).click();
    await expect(page.getByText(/Demo only — do not paste real personal data/i)).toHaveCount(1);
    await expect(page.getByText("Commit")).toBeVisible();
    await expect(page.getByText("Artifact")).toBeVisible();

    await page.getByRole("button", { name: "IntentFit" }).click();
    await expect(page).toHaveURL(/#overview$/);
    await expect(page.getByRole("navigation", { name: /primary views/i })).toHaveCount(0);
    await expect(page.getByTestId("spec-intent-count")).toHaveText("77");

    expect(errors).toEqual([]);
  });

  test("desktop 1440x900 dark: renders single h1, dynamic contract specs, zero overflow, zero console errors", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockHealthz(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/#overview");
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(page.getByTestId("spec-intent-count")).toHaveText("77");
    await expect(page.getByTestId("spec-queue-count")).toHaveText("8");
    await expect(page.getByTestId("spec-energy-threshold")).toHaveText("> -6.0");

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });

  test("mobile 360x800 dark: zero horizontal overflow and single h1 on #overview", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });
    page.on("pageerror", (err) => errors.push(err.message));

    await mockHealthz(page);
    await page.setViewportSize({ width: 360, height: 800 });
    await page.goto("/#overview");
    await page.getByRole("button", { name: /switch to dark mode/i }).click();
    await expect(page.locator("html")).toHaveClass(/dark/);

    await expect(page.locator("h1")).toHaveCount(1);
    await expect(page.getByTestId("spec-intent-count")).toHaveText("77");
    await expect(page.getByTestId("spec-queue-count")).toHaveText("8");

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth,
    );
    expect(overflow).toBe(false);
    expect(errors).toEqual([]);
  });
});
