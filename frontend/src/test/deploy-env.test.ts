import { describe, expect, it } from "vitest";
import {
  apiOriginFromBaseUrl,
  assertDeployEnv,
  buildConnectSrcMeta,
} from "../../deploy-env";

type Env = Record<string, string | undefined>;

const ORIGIN = "https://example-ws--intentfit-api.modal.run";
const PROD_LIVE: Env = {
  VERCEL_ENV: "production",
  VITE_API_MODE: "live",
  VITE_API_BASE_URL: ORIGIN,
};
const HINT = /baked at build time/i;

function captureError(fn: () => void): Error {
  let caught: unknown;
  try {
    fn();
  } catch (err) {
    caught = err;
  }
  expect(caught).toBeInstanceOf(Error);
  return caught as Error;
}

function expectDeployError(env: Env, variable: string, pattern: RegExp): void {
  const err = captureError(() => assertDeployEnv(env));
  expect(err.message).toContain(variable);
  expect(err.message).toMatch(pattern);
}

describe("apiOriginFromBaseUrl", () => {
  it("returns the origin with path segments and trailing slashes stripped", () => {
    expect(apiOriginFromBaseUrl(ORIGIN)).toBe(ORIGIN);
    expect(apiOriginFromBaseUrl(`${ORIGIN}/`)).toBe(ORIGIN);
    expect(apiOriginFromBaseUrl(`${ORIGIN}/v1/route?x=1`)).toBe(ORIGIN);
    expect(apiOriginFromBaseUrl("http://localhost:8000/api/")).toBe("http://localhost:8000");
    expect(apiOriginFromBaseUrl("https://api.example.test:8443/")).toBe(
      "https://api.example.test:8443",
    );
  });

  it("returns null for empty or undefined base URLs (same-origin proxy)", () => {
    expect(apiOriginFromBaseUrl("")).toBeNull();
    expect(apiOriginFromBaseUrl("   ")).toBeNull();
    expect(apiOriginFromBaseUrl(undefined)).toBeNull();
  });

  it("throws for unparsable URLs and non-http(s) schemes", () => {
    for (const bad of [
      "not a url",
      "example-ws--intentfit-api.modal.run",
      "ftp://example.test",
      "ws://example.test",
      "javascript:alert(1)",
    ]) {
      expect(() => apiOriginFromBaseUrl(bad)).toThrow(/Invalid API base URL/);
    }
  });
});

describe("assertDeployEnv", () => {
  it("is a no-op outside Vercel production without INTENTFIT_REQUIRE_LIVE=1", () => {
    expect(() => assertDeployEnv({})).not.toThrow();
    expect(() => assertDeployEnv({ VERCEL_ENV: "preview", VITE_API_MODE: "mock" })).not.toThrow();
    expect(() => assertDeployEnv({ VERCEL_ENV: "development", VITE_API_MODE: "mock" })).not.toThrow();
    expect(() =>
      assertDeployEnv({ VITE_API_MODE: "mock", INTENTFIT_REQUIRE_LIVE: "0" }),
    ).not.toThrow();
  });

  it("passes for a live production build with a valid https origin", () => {
    expect(() => assertDeployEnv(PROD_LIVE)).not.toThrow();
    expect(() =>
      assertDeployEnv({ ...PROD_LIVE, VITE_API_BASE_URL: `${ORIGIN}/` }),
    ).not.toThrow();
  });

  it("throws when VITE_API_MODE is missing or mock in production", () => {
    expectDeployError(
      { VERCEL_ENV: "production", VITE_API_BASE_URL: ORIGIN },
      "VITE_API_MODE",
      /unset.*baked at build time/i,
    );
    expectDeployError(
      { ...PROD_LIVE, VITE_API_MODE: "mock" },
      "VITE_API_MODE",
      /"mock"/,
    );
  });

  it("throws when VITE_API_BASE_URL is missing or not https in production", () => {
    expectDeployError({ VERCEL_ENV: "production", VITE_API_MODE: "live" }, "VITE_API_BASE_URL", HINT);
    expectDeployError(
      { ...PROD_LIVE, VITE_API_BASE_URL: "http://example-ws--intentfit-api.modal.run" },
      "VITE_API_BASE_URL",
      /https/,
    );
  });

  it("rejects base URLs with a path, query, hash, credentials, or bad scheme", () => {
    for (const value of [
      `${ORIGIN}/api`,
      `${ORIGIN}/v1/route`,
      `${ORIGIN}?debug=1`,
      `${ORIGIN}/?debug=1`,
      `${ORIGIN}#frag`,
      "https://user:pass@example-ws--intentfit-api.modal.run",
      "https://user@example-ws--intentfit-api.modal.run",
      "ftp://example-ws--intentfit-api.modal.run",
      "not-a-url",
    ]) {
      expectDeployError({ ...PROD_LIVE, VITE_API_BASE_URL: value }, "VITE_API_BASE_URL", HINT);
    }
  });

  it("enforces live mode when INTENTFIT_REQUIRE_LIVE=1 even outside Vercel production", () => {
    expectDeployError(
      { INTENTFIT_REQUIRE_LIVE: "1", VITE_API_MODE: "mock" },
      "VITE_API_MODE",
      HINT,
    );
    expect(() =>
      assertDeployEnv({ INTENTFIT_REQUIRE_LIVE: "1", ...PROD_LIVE, VERCEL_ENV: undefined }),
    ).not.toThrow();
  });
});

describe("buildConnectSrcMeta", () => {
  it("returns a connect-src meta tag with the live API origin", () => {
    expect(buildConnectSrcMeta({ VITE_API_MODE: "live", VITE_API_BASE_URL: ORIGIN }, true)).toBe(
      `<meta http-equiv="Content-Security-Policy" content="connect-src 'self' ${ORIGIN}" />`,
    );
  });

  it("allows only 'self' when the live base URL is empty", () => {
    expect(buildConnectSrcMeta({ VITE_API_MODE: "live" }, true)).toBe(
      `<meta http-equiv="Content-Security-Policy" content="connect-src 'self'" />`,
    );
  });

  it("returns null for mock builds", () => {
    for (const isProdBuild of [true, false]) {
      expect(
        buildConnectSrcMeta({ VITE_API_MODE: "mock", VITE_API_BASE_URL: ORIGIN }, isProdBuild),
      ).toBeNull();
    }
  });

  it("treats an unset mode as live only in a production build", () => {
    expect(buildConnectSrcMeta({ VITE_API_BASE_URL: ORIGIN }, true)).toContain(
      `connect-src 'self' ${ORIGIN}`,
    );
    expect(buildConnectSrcMeta({ VITE_API_BASE_URL: ORIGIN }, false)).toBeNull();
    expect(buildConnectSrcMeta({}, false)).toBeNull();
  });

  it("uses the URL origin so a payload cannot break out of the content attribute", () => {
    const meta = buildConnectSrcMeta(
      { VITE_API_MODE: "live", VITE_API_BASE_URL: `${ORIGIN}/"><script>alert(1)</script>` },
      true,
    );
    expect(meta).toBe(
      `<meta http-equiv="Content-Security-Policy" content="connect-src 'self' ${ORIGIN}" />`,
    );
    expect(meta).not.toContain("<script");
    expect(meta).not.toContain("alert");
    expect(() =>
      buildConnectSrcMeta({ VITE_API_MODE: "live", VITE_API_BASE_URL: 'https://exa"mple.test' }, true),
    ).toThrow(/VITE_API_BASE_URL/);
  });

  it("throws for invalid live base URLs instead of emitting a broken CSP", () => {
    expect(() =>
      buildConnectSrcMeta({ VITE_API_MODE: "live", VITE_API_BASE_URL: "ws://example.test" }, true),
    ).toThrow(/VITE_API_BASE_URL/);
  });
});
