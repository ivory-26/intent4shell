/**
 * Build-time deploy environment helpers for the Vercel production build.
 *
 * Plain TypeScript with no Vite runtime imports so the functions can be unit
 * tested directly. Vite bakes `VITE_*` values into the bundle at build time,
 * so every check here runs during `vite build` and takes an explicit env record.
 */

export type DeployEnv = Record<string, string | undefined>;

const BUILD_TIME_HINT =
  "Vite env is baked at build time: set it in the Vercel Production environment and rebuild.";

// URL origins are already normalized, but keep a strict allowlist so a value
// can never break out of a CSP content attribute.
const SAFE_ORIGIN = /^[A-Za-z0-9.:/-]+$/;

function deployEnvError(variable: string, problem: string): Error {
  return new Error(`[deploy-env] ${variable} ${problem}. ${BUILD_TIME_HINT}`);
}

/**
 * Returns the URL origin for an API base URL, or null when the base URL is
 * empty (meaning same-origin relative calls behind a reverse proxy).
 * Throws when the value is unparsable or not http(s).
 */
export function apiOriginFromBaseUrl(
  baseUrl: string | undefined | null,
): string | null {
  const raw = baseUrl?.trim() ?? "";
  if (raw === "") return null;
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    throw new Error(
      `Invalid API base URL "${raw}": expected an absolute http(s) URL.`,
    );
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(
      `Invalid API base URL "${raw}": protocol must be http: or https:.`,
    );
  }
  return url.origin;
}

/**
 * Fails the build when a production deploy would ship a mock-mode bundle.
 * Active when Vercel builds the production environment or when explicitly
 * forced with INTENTFIT_REQUIRE_LIVE=1. No-op otherwise.
 */
export function assertDeployEnv(env: DeployEnv): void {
  const isProdDeploy = env.VERCEL_ENV === "production";
  const requireLive = env.INTENTFIT_REQUIRE_LIVE === "1";
  if (!isProdDeploy && !requireLive) return;

  const mode = env.VITE_API_MODE;
  if (mode !== "live") {
    throw deployEnvError(
      "VITE_API_MODE",
      `must be "live" for a production build (got ${mode ? `"${mode}"` : "unset"})`,
    );
  }

  const rawBaseUrl = env.VITE_API_BASE_URL?.trim() ?? "";
  if (rawBaseUrl === "") {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      "must be set to the deployed API origin for a production build",
    );
  }

  let url: URL;
  try {
    url = new URL(rawBaseUrl);
  } catch {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      `must be an absolute URL (got "${rawBaseUrl}")`,
    );
  }

  if (url.protocol !== "https:") {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      `must use https:// in production (got "${url.protocol}")`,
    );
  }
  if (url.username !== "" || url.password !== "") {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      "must not contain credentials (user:pass@)",
    );
  }
  if (
    url.search !== "" ||
    url.hash !== "" ||
    rawBaseUrl.includes("?") ||
    rawBaseUrl.includes("#")
  ) {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      "must not contain a query string or hash",
    );
  }
  if (url.pathname !== "/" && url.pathname !== "") {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      `must point at the API origin root with no path (got "${url.pathname}")`,
    );
  }
  if (!SAFE_ORIGIN.test(url.origin)) {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      "origin contains characters that are not allowed in a CSP source",
    );
  }
}

/**
 * Builds the `<meta http-equiv="Content-Security-Policy">` tag that restricts
 * `connect-src` to the site itself plus the live API origin. Returns null for
 * mock-mode builds (which must stay free of the CSP tag) and for dev.
 *
 * Mirrors getApiMode(): VITE_API_MODE "live" is live, "mock" is mock, and an
 * unset/unknown value follows the prod-build flag.
 */
export function buildConnectSrcMeta(
  env: DeployEnv,
  isProdBuild: boolean,
): string | null {
  const mode = env.VITE_API_MODE;
  const isLive = mode === "live" || (mode !== "mock" && isProdBuild);
  if (!isLive) return null;

  let origin: string | null;
  try {
    origin = apiOriginFromBaseUrl(env.VITE_API_BASE_URL);
  } catch (err) {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      err instanceof Error ? err.message : "is invalid",
    );
  }
  if (origin !== null && !SAFE_ORIGIN.test(origin)) {
    throw deployEnvError(
      "VITE_API_BASE_URL",
      "origin contains characters that are not allowed in a CSP source",
    );
  }

  const sources = origin ? `'self' ${origin}` : "'self'";
  return `<meta http-equiv="Content-Security-Policy" content="connect-src ${sources}" />`;
}
