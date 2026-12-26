# API Examples

Target contract v1.2.0 (see [CONTRACTS.md](CONTRACTS.md); exact schemas will be committed under
`contracts/`). Values below are **illustrative only**. Local base: `http://localhost:8000`;
cloud base: your Modal URL. Interactive docs: `/docs` (Swagger UI), `/openapi.json`.

## Health & readiness

```sh
curl -s http://localhost:8000/healthz | jq
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8000/readyz
curl -s http://localhost:8000/metrics | head
```

`/healthz` returns status, runtime_mode, models_loaded, active_precision, base_model, dataset,
training_rung, commit_sha, artifact_sha256, contract_version, micro_batching, feedback_storage,
otel_enabled. `/readyz` returns 503 with reasons until warmup completes.

## Route one message

```sh
curl -s -X POST http://localhost:8000/v1/route \
  -H 'Content-Type: application/json' \
  -d '{"text":"my card got swallowed by the ATM yesterday, how do I get it back?","model":"tuned"}' | jq
```

```json
{
  "request_id": "req_0123456789abcdef",
  "model": "tuned",
  "predicted_intent": "card_swallowed",
  "confidence": 0.93,
  "review_recommendation": "AUTO_ROUTE",
  "needs_review": false,
  "action": "AUTO_ROUTE",
  "queue": {"id": "atm_cash", "name": "ATM & Cash"},
  "risk_tier": "MEDIUM",
  "top3": [{"intent": "card_swallowed", "probability": 0.93, "queue_id": "atm_cash", "risk_tier": "MEDIUM"}],
  "signals": {"p1": 0.93, "p2": 0.02, "margin": 0.91, "entropy_norm": 0.08,
              "energy_score": -3.2, "oos_flagged": false, "cross_queue_conflict": false},
  "reason_codes": ["AUTO_ROUTE_GATES_PASSED"],
  "explanation": "Routed automatically to ATM & Cash: calibrated confidence 93% passes the MEDIUM tier floor with a wide margin and low entropy.",
  "latency_ms": 18.4,
  "runtime_used": "onnx_int8",
  "model_version": "tuned-rung4",
  "policy_version": "tuned-v1.0.0",
  "policy_overridden": false,
  "contract_version": "1.2.0"
}
```

Use `"model":"baseline"` for the Rung 0 vanilla fine-tune (raw softmax, labelled as such).
OOS escalation: `"action": "HUMAN_ESCALATE"`, `"reason_codes": ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"]`.

## Compare baseline vs tuned

```sh
curl -s -X POST http://localhost:8000/v1/compare \
  -H 'Content-Type: application/json' \
  -d '{"text":"I think someone got into my account and there is a transfer I do not recognize."}' | jq
```

Response: `{ "baseline": RouteResponse, "tuned": RouteResponse, "delta_flags": ["ACTION_CHANGED", "..."] }`.

## Batch (JSON or CSV/TSV upload)

```sh
# JSON items
curl -s -X POST http://localhost:8000/v1/route/batch \
  -H 'Content-Type: application/json' \
  -d '{"items":[{"id":"1","text":"my card was swallowed","label":"card_swallowed"},{"id":"2","text":"where is my refund?"}],"model":"tuned"}' | jq

# Multipart CSV (columns may use aliases: message/intent, query/label, etc.)
curl -s -X POST http://localhost:8000/v1/route/batch \
  -F 'file=@messages.csv' -F 'model=tuned' | jq
```

Limits: ≤500 items, CSV ≤5 MiB, per-item `ok:false` errors do not fail the whole request.
Summary includes action/tier/queue counts; scored metrics only when labels map to the 77 intents.

## Feedback (Confirm / Override)

```sh
curl -s -X POST http://localhost:8000/v1/feedback \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"req_0123456789abcdef","feedback_type":"override","corrected_intent":"card_not_working","note":"message said swallowed but actually not working"}' | jq
curl -s http://localhost:8000/v1/feedback/stats | jq
```

Errors: unknown `request_id` → 404; invalid `corrected_intent` → 422; duplicate conflicting
event → 409; storage disabled → 202 `{"persisted": false}`. No raw text is stored.

## Policy overlay

```sh
curl -s http://localhost:8000/v1/policy?model=tuned | jq
curl -s -X PUT http://localhost:8000/v1/policy \
  -H 'Content-Type: application/json' \
  -d '{"model":"tuned","tier_thresholds":{"HIGH":{"auto_min_p1":0.92,"assist_min_p1":0.6}}}' | jq
curl -s -X DELETE "http://localhost:8000/v1/policy?model=tuned" -o /dev/null -w "%{http_code}\n"
```

Partial validated overlay, in-memory, versioned; `policy_overridden: true` in responses until reset.

## Reports

```sh
for name in eval_summary ablation_table validation_logits error_taxonomy noisy_train_audit k6_summary training_log augmentation_report; do
  curl -s -o /dev/null -w "$name %{http_code}\n" "http://localhost:8000/v1/reports/$name"
done
curl -s --compressed http://localhost:8000/v1/reports/eval_summary | jq
```

Unknown/missing report → 404 (no filesystem path input). `event_input_summary` exists only after
event-day ingestion.

## Error envelope and status codes

```json
{"error": {"code": "LIMIT_EXCEEDED", "message": "text exceeds 2000 characters", "details": {"max": 2000}, "request_id": "req_0123456789abcdef"}}
```

| Status | When |
|---|---|
| 400 / 422 | Schema, bounds, unknown label, malformed CSV/JSON (no user text echoed) |
| 404 | Unknown report, unknown `request_id` |
| 409 | Conflicting duplicate feedback |
| 413 | Body/CSV over cap |
| 429 | Rate limit; `Retry-After` header |
| 503 | Not ready, overlay/batcher overloaded, feedback store unavailable |
| 202 | Feedback accepted but storage disabled (`persisted: false`) |

## Python example

```python
import requests
base = "http://localhost:8000"
r = requests.post(f"{base}/v1/route", json={"text": "my transfer hasn't arrived"}, timeout=10)
r.raise_for_status()
data = r.json()
print(data["predicted_intent"], data["confidence"], data["review_recommendation"], data["needs_review"])
```
