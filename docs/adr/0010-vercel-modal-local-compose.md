# ADR-0010: Vercel static frontend, Modal backend, local Compose primary stage

**Status:** accepted (2026-12-24)

## Context
The prototype needs a public cloud URL for submission plus a reliable live demo during a 5.25-hour
evaluation window on a laptop. Modal offers scale-to-zero and $0.33–$0.66 for the eval window;
Vercel serves the static Vite build. Hugging Face Spaces Docker was already ruled out (paid-only).

## Decision
- **Frontend:** static `dist/` on **Vercel only** (team choice; Cloudflare Pages config dropped),
  SPA rewrites + security headers, build-time `VITE_API_MODE=live` and `VITE_API_BASE_URL=<Modal
  URL>`; CORS allowlist contains the exact Vercel origin.
- **Backend cloud:** Modal `@modal.asgi_app()` wrapper, read-only artifacts Volume, RW feedback
  Volume, `max_containers=1`, `min_containers=0` except Saturday 09:00–14:50 IST, region unset,
  preemptible.
- **Primary live stage:** local Docker Compose (Nginx SPA + FastAPI ONNX + SQLite named volume)
  because local latency is predictable and offline-resilient; optional Cloudflare Quick Tunnel
  backup. Modal URL remains the cloud submission link.

## Alternatives considered
- Cloudflare Pages only or both configs — user selected Vercel only; one path simplifies CORS/runbook.
- Modal frontend/API single origin — Modal is not built for static hosting/UI.
- Cloud-only demo — cold starts/rate limits on venue network; local backup safer.

## Consequences
- Rebuilding the Vercel frontend is required if the Modal URL changes (VITE baked at build).
- No redeploy during the eval window; `min_containers` flip is a documented manual step.
- If Modal fails, local Compose + README honest status is the documented fallback.
