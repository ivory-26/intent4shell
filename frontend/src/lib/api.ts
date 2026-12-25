import { buildMockBatchResponse } from "./mockBatch";
import {
  buildMockCompareResponse,
  buildMockRouteResponse,
} from "./mockTriage";
import type { LabelMapData, QueueMapData } from "./policyMath";
import type {
  ApiErrorEnvelope,
  BatchRouteRequest,
  BatchRouteResponse,
  CompareResponse,
  FeedbackRequest,
  FeedbackResponse,
  FeedbackStatsResponse,
  HealthzResponse,
  ModelKey,
  PolicyOverlay,
  PolicyResponse,
  ReportName,
  RouteRequest,
  RouteResponse,
} from "./types";

export type ApiMode = "mock" | "live";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;
  readonly requestId?: string;
  readonly isOffline: boolean;

  constructor(params: {
    status: number;
    code: string;
    message: string;
    details?: Record<string, unknown>;
    requestId?: string;
    isOffline?: boolean;
  }) {
    super(params.message);
    this.name = "ApiError";
    this.status = params.status;
    this.code = params.code;
    this.details = params.details ?? {};
    this.requestId = params.requestId;
    this.isOffline = params.isOffline ?? false;
  }
}

export interface RequestOptions {
  signal?: AbortSignal;
  maxRetries?: number;
  baseDelayMs?: number;
}

export function getApiMode(): ApiMode {
  const raw = import.meta.env.VITE_API_MODE;
  if (raw === "live") return "live";
  if (raw === "mock") return "mock";
  return import.meta.env.PROD ? "live" : "mock";
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL ?? "";
  return configured.replace(/\/+$/, "");
}

export function resolveMockContractUrl(filename: string): string {
  const clean = filename.replace(/^\/+/, "");
  return `/contracts/${clean}`;
}

function abortableSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function parseRetryAfterMs(headerValue: string | null, fallbackMs: number): number {
  if (!headerValue) return fallbackMs;
  const seconds = Number(headerValue);
  if (Number.isFinite(seconds) && seconds >= 0) {
    return Math.min(seconds * 1000, 10_000);
  }
  return fallbackMs;
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  const headerReqId = res.headers.get("X-Request-ID") ?? undefined;
  try {
    const json = (await res.json()) as Partial<ApiErrorEnvelope>;
    if (json && json.error && typeof json.error.message === "string") {
      return new ApiError({
        status: res.status,
        code: json.error.code ?? `HTTP_${res.status}`,
        message: json.error.message,
        details: json.error.details ?? {},
        requestId: json.error.request_id ?? headerReqId,
      });
    }
  } catch {
    // Non-JSON error body
  }
  return new ApiError({
    status: res.status,
    code: `HTTP_${res.status}`,
    message: res.statusText || `Request failed with status ${res.status}`,
    requestId: headerReqId,
  });
}

async function fetchJsonWithBackoff<T>(
  url: string,
  init: RequestInit,
  options: RequestOptions = {},
): Promise<T> {
  const maxRetries = options.maxRetries ?? 2;
  const baseDelayMs = options.baseDelayMs ?? 300;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    let res: Response;
    try {
      res = await fetch(url, { ...init, signal: options.signal });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        throw err;
      }
      throw new ApiError({
        status: 0,
        code: "NETWORK_OFFLINE",
        message: "Unable to reach the API server.",
        isOffline: true,
      });
    }

    if (res.status === 429 && attempt < maxRetries) {
      const waitMs = parseRetryAfterMs(
        res.headers.get("Retry-After"),
        baseDelayMs * 2 ** attempt,
      );
      await abortableSleep(waitMs, options.signal);
      continue;
    }

    if (!res.ok) {
      throw await parseErrorResponse(res);
    }

    if (res.status === 204) {
      return undefined as T;
    }

    return (await res.json()) as T;
  }

  throw new ApiError({
    status: 429,
    code: "RATE_LIMITED",
    message: "Rate limit exceeded after retries.",
  });
}

async function fetchMockJson<T>(
  filename: string,
  options: RequestOptions = {},
): Promise<T> {
  const url = resolveMockContractUrl(filename);
  let res: Response;
  try {
    res = await fetch(url, { signal: options.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError({
      status: 0,
      code: "MISSING_MOCK_CONTRACT",
      message: `Mock contract "${filename}" could not be loaded.`,
      isOffline: true,
    });
  }

  const contentType = res.headers.get("content-type") ?? "";
  if (!res.ok || !contentType.includes("application/json")) {
    throw new ApiError({
      status: res.ok ? 404 : res.status,
      code: "MISSING_MOCK_CONTRACT",
      message: `Mock contract "${filename}" is not available yet (awaiting contracts #1).`,
    });
  }

  return (await res.json()) as T;
}

export async function getHealthz(options?: RequestOptions): Promise<HealthzResponse> {
  if (getApiMode() === "mock") {
    return fetchMockJson<HealthzResponse>("healthz.sample.json", options);
  }
  return fetchJsonWithBackoff<HealthzResponse>(
    `${getApiBaseUrl()}/healthz`,
    { method: "GET" },
    options,
  );
}

export async function routeMessage(
  body: RouteRequest,
  options?: RequestOptions,
): Promise<RouteResponse> {
  if (getApiMode() === "mock") {
    const [sampleRoute, sampleCompare, policy, queueMap] = await Promise.all([
      fetchMockJson<RouteResponse>("route_response.sample.json", options),
      fetchMockJson<CompareResponse>("compare_response.sample.json", options),
      fetchMockJson<PolicyResponse["policy"]>("routing_policy.json", options),
      fetchMockJson<QueueMapData>("queue_map.json", options),
    ]);
    return buildMockRouteResponse({
      text: body.text,
      model: body.model ?? "tuned",
      sampleRoute,
      sampleCompare,
      policy,
      queueMap,
    });
  }
  return fetchJsonWithBackoff<RouteResponse>(
    `${getApiBaseUrl()}/v1/route`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    options,
  );
}

export async function compareMessage(
  text: string,
  options?: RequestOptions,
): Promise<CompareResponse> {
  if (getApiMode() === "mock") {
    const [sampleRoute, sampleCompare, policy, queueMap] = await Promise.all([
      fetchMockJson<RouteResponse>("route_response.sample.json", options),
      fetchMockJson<CompareResponse>("compare_response.sample.json", options),
      fetchMockJson<PolicyResponse["policy"]>("routing_policy.json", options),
      fetchMockJson<QueueMapData>("queue_map.json", options),
    ]);
    return buildMockCompareResponse({
      text,
      sampleRoute,
      sampleCompare,
      policy,
      queueMap,
    });
  }
  return fetchJsonWithBackoff<CompareResponse>(
    `${getApiBaseUrl()}/v1/compare`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    },
    options,
  );
}

export async function getLabelMap(
  options?: RequestOptions,
): Promise<LabelMapData> {
  return fetchMockJson<LabelMapData>("label_map.json", options);
}

export async function getQueueMap(
  options?: RequestOptions,
): Promise<QueueMapData> {
  return fetchMockJson<QueueMapData>("queue_map.json", options);
}

export async function routeBatch(
  body: BatchRouteRequest,
  options?: RequestOptions,
): Promise<BatchRouteResponse> {
  if (getApiMode() === "mock") {
    const [sampleRoute, sampleCompare, policy, queueMap, labelMap] =
      await Promise.all([
        fetchMockJson<RouteResponse>("route_response.sample.json", options),
        fetchMockJson<CompareResponse>("compare_response.sample.json", options),
        fetchMockJson<PolicyResponse["policy"]>("routing_policy.json", options),
        fetchMockJson<QueueMapData>("queue_map.json", options),
        fetchMockJson<LabelMapData>("label_map.json", options),
      ]);
    return buildMockBatchResponse({
      items: body.items,
      model: body.model ?? "tuned",
      sampleRoute,
      sampleCompare,
      policy,
      queueMap,
      labelMap,
    });
  }
  return fetchJsonWithBackoff<BatchRouteResponse>(
    `${getApiBaseUrl()}/v1/route/batch`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    options,
  );
}

export interface EventInputSummary {
  provenance: string;
  source: string;
  used_for_training: boolean;
  received_at?: string;
  file_name?: string;
  file_sha256?: string;
  format?: string;
  n: number;
  n_errors?: number;
  model?: string;
  model_version?: string;
  policy_version?: string;
  runtime_used?: string;
  actions: Record<"AUTO_ROUTE" | "AGENT_ASSIST" | "HUMAN_ESCALATE", number>;
  review_rate?: number;
  confidence_quantiles?: {
    p50?: number;
    p90?: number;
    p95?: number;
    p99?: number;
  };
  label_match?: {
    matched: number;
    unmatched: number;
    label_valid_false: number;
    labels_present: boolean;
  };
  scored?: {
    accuracy_top1: number | null;
    accuracy_top3: number | null;
    macro_f1: number | null;
    weighted_f1: number | null;
    ece15: number | null;
    auto_route_precision?: number | null;
    coverage?: number | null;
  } | null;
}

export async function getEventInputSummary(
  options?: RequestOptions,
): Promise<EventInputSummary | null> {
  try {
    return await getReport<EventInputSummary>("event_input_summary", options);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    if (err instanceof ApiError && (err.status === 404 || err.code === "MISSING_MOCK_CONTRACT")) {
      return null;
    }
    return null;
  }
}

export async function submitFeedback(
  body: FeedbackRequest,
  options?: RequestOptions,
): Promise<FeedbackResponse> {
  if (getApiMode() === "mock") {
    throw new ApiError({
      status: 501,
      code: "MOCK_MODE_READ_ONLY",
      message: "Feedback persistence is disabled in mock mode.",
    });
  }
  return fetchJsonWithBackoff<FeedbackResponse>(
    `${getApiBaseUrl()}/v1/feedback`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    options,
  );
}

export async function getFeedbackStats(
  options?: RequestOptions,
): Promise<FeedbackStatsResponse> {
  if (getApiMode() === "mock") {
    throw new ApiError({
      status: 501,
      code: "MOCK_MODE_READ_ONLY",
      message: "Feedback stats require a live backend.",
    });
  }
  return fetchJsonWithBackoff<FeedbackStatsResponse>(
    `${getApiBaseUrl()}/v1/feedback/stats`,
    { method: "GET" },
    options,
  );
}

export async function getReport<T = unknown>(
  name: ReportName,
  options?: RequestOptions,
): Promise<T> {
  if (getApiMode() === "mock") {
    return fetchMockJson<T>(`${name}.mock.json`, options);
  }
  return fetchJsonWithBackoff<T>(
    `${getApiBaseUrl()}/v1/reports/${name}`,
    { method: "GET" },
    options,
  );
}

export async function getPolicy(
  model: ModelKey = "tuned",
  options?: RequestOptions,
): Promise<PolicyResponse> {
  if (getApiMode() === "mock") {
    const policy = await fetchMockJson<PolicyResponse["policy"]>(
      "routing_policy.json",
      options,
    );
    return {
      model,
      base_version: policy.model_version,
      overlay_version: "base",
      policy_overridden: false,
      policy,
    };
  }
  return fetchJsonWithBackoff<PolicyResponse>(
    `${getApiBaseUrl()}/v1/policy?model=${encodeURIComponent(model)}`,
    { method: "GET" },
    options,
  );
}

export async function updatePolicy(
  overlay: PolicyOverlay,
  options?: RequestOptions,
): Promise<PolicyResponse> {
  if (getApiMode() === "mock") {
    throw new ApiError({
      status: 501,
      code: "MOCK_MODE_READ_ONLY",
      message: "Live policy overlays are disabled in mock mode.",
    });
  }
  return fetchJsonWithBackoff<PolicyResponse>(
    `${getApiBaseUrl()}/v1/policy`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(overlay),
    },
    options,
  );
}

export async function resetPolicy(
  model: ModelKey | "both" = "tuned",
  options?: RequestOptions,
): Promise<void> {
  if (getApiMode() === "mock") {
    throw new ApiError({
      status: 501,
      code: "MOCK_MODE_READ_ONLY",
      message: "Live policy reset is disabled in mock mode.",
    });
  }
  return fetchJsonWithBackoff<void>(
    `${getApiBaseUrl()}/v1/policy?model=${encodeURIComponent(model)}`,
    { method: "DELETE" },
    options,
  );
}
