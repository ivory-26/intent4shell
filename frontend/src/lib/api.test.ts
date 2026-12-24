import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, getApiMode, resolveMockContractUrl, routeMessage } from "./api";

describe("api client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("resolves mock contract URLs cleanly", () => {
    expect(resolveMockContractUrl("healthz.sample.json")).toBe(
      "/contracts/healthz.sample.json",
    );
    expect(resolveMockContractUrl("/route_response.sample.json")).toBe(
      "/contracts/route_response.sample.json",
    );
  });

  it("parses structured API error envelopes in live mode", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.stubEnv("VITE_API_BASE_URL", "http://localhost:8000");

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          error: {
            code: "LIMIT_EXCEEDED",
            message: "text exceeds 2000 characters",
            details: { max: 2000 },
            request_id: "req_0123456789abcdef",
          },
        }),
        { status: 422, headers: { "Content-Type": "application/json" } },
      ),
    );

    await expect(routeMessage({ text: "hello" })).rejects.toMatchObject({
      name: "ApiError",
      status: 422,
      code: "LIMIT_EXCEEDED",
      requestId: "req_0123456789abcdef",
      isOffline: false,
    } satisfies Partial<ApiError>);
  });

  it("retries once on 429 honoring Retry-After", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.stubEnv("VITE_API_BASE_URL", "http://localhost:8000");

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response("", { status: 429, headers: { "Retry-After": "0" } }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ request_id: "req_ok" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );

    const res = await routeMessage({ text: "test" }, { baseDelayMs: 1 });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(res.request_id).toBe("req_ok");
  });

  it("defaults getApiMode to live in production when unset", () => {
    vi.stubEnv("VITE_API_MODE", "");
    vi.stubEnv("PROD", true);
    expect(getApiMode()).toBe("live");
  });

  it("propagates AbortSignal cancellation", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.stubEnv("VITE_API_BASE_URL", "http://localhost:8000");

    const controller = new AbortController();
    controller.abort();

    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(
      new DOMException("Aborted", "AbortError"),
    );

    await expect(
      routeMessage({ text: "test" }, { signal: controller.signal }),
    ).rejects.toMatchObject({ name: "AbortError" });
  });
});
