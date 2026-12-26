# Root command surface for IntentFit / intent4shell.
# Recipes are POSIX sh compatible: run in Git Bash on Windows and Linux/macOS.
# Run `make help` for the target list. Override Python with: make <target> PYTHON=python3

SHELL := /bin/sh
PYTHON ?= python
BENCH_ARGS ?=
PREFLIGHT_ARGS ?=

.PHONY: help install-hooks hooks-check docs-check contracts-check \
  test ml-test typecheck build-fe up down bench preflight demo-reset \
  ingest-event verify hygiene release-test release-plan release-verify live-sha

# List every target and its purpose (default target).
help:
	@echo "IntentFit / intent4shell - root make targets"
	@echo ""
	@echo "  make help                                    Show this help"
	@echo "  make install-hooks                           Install .githooks/pre-commit via scripts/install-hooks.sh"
	@echo "  make hooks-check                             Verify core.hooksPath is .githooks"
	@echo "  make docs-check                              Check required docs and relative Markdown links"
	@echo "  make contracts-check                         Validate frozen v1.2.0 contracts, schemas, and mocks"
	@echo "  make verify                                  Run hooks-check, docs-check, and contracts-check"
	@echo "  make test                                    Backend unit tests in stub mode"
	@echo "  make ml-test                                 ML lane tests (ml/tests)"
	@echo "  make typecheck                               Frontend TypeScript check (no emit)"
	@echo "  make build-fe                                Frontend production build (frontend/dist)"
	@echo "  make up                                      Start local Docker Compose stack (detached, rebuild)"
	@echo "  make down                                    Stop local Docker Compose stack"
	@echo "  make bench [BENCH_ARGS=--quick]              Run k6 benchmarks via infra-eval/k6/run_benchmarks.sh"
	@echo "  make preflight [PREFLIGHT_ARGS=...]          Run infra-eval/preflight.sh"
	@echo "  make demo-reset                              Reset demo policy overlay and feedback DB"
	@echo "  make ingest-event FILE=<path> [LABELED=auto]"
	@echo "                                               Inference-only event-day ingest (ml/src/ingest_event.py)"
	@echo "  make hygiene                                 Repo hygiene audit (secrets, weights, DB, status, hook, attribution)"
	@echo "  make release-test                            Tests for scripts/release/"
	@echo "  make release-plan                            Dry-run freeze prechecks and tag/Release plan (changes nothing)"
	@echo "  make release-verify                          Verify the published v1.0-freeze tag and Release assets"
	@echo "  make live-sha [LIVE_SHA_ARGS=...]            Check README and live /healthz commit sha against the tag"
	@echo ""
	@echo "Variables: PYTHON=$(PYTHON) (default: python); BENCH_ARGS, PREFLIGHT_ARGS, FILE, LABELED"

# --- Repository hooks and checks -------------------------------------------

# Install versioned git hooks (.githooks/pre-commit).
install-hooks:
	bash scripts/install-hooks.sh

# Verify git core.hooksPath points at .githooks.
hooks-check:
	@test "$$(git config --get core.hooksPath)" = ".githooks" || { echo "Hooks not installed. Run: make install-hooks" >&2; exit 1; }
	@echo "hooks: ok (.githooks)"

# Validate required docs exist and relative Markdown links resolve.
docs-check:
	@bash scripts/docs-check.sh

# Validate frozen v1.2.0 contracts, schemas, and mocks.
contracts-check:
	@$(PYTHON) scripts/check_contracts.py

# --- Tests and frontend build ----------------------------------------------

# Backend unit tests in stub mode.
test:
	INFERENCE_STUB=true FEEDBACK_STORAGE=disabled $(PYTHON) -m pytest backend/tests -q

# ML lane tests (ml/tests).
ml-test:
	$(PYTHON) -m pytest ml/tests -q

# Frontend TypeScript check (no emit).
typecheck:
	cd frontend && npm run typecheck

# Frontend production build (frontend/dist).
build-fe:
	cd frontend && npm run build

# --- Local stack and evaluation helpers ------------------------------------

# Start local Docker Compose stack detached, rebuilding images.
up:
	docker compose -f infra-eval/docker-compose.yml up -d --build

# Stop local Docker Compose stack.
down:
	docker compose -f infra-eval/docker-compose.yml down

# Run k6 benchmarks; optional quick mode: make bench BENCH_ARGS=--quick.
bench:
	bash infra-eval/k6/run_benchmarks.sh $(BENCH_ARGS)

# Run the pre-delivery preflight script; optional PREFLIGHT_ARGS.
preflight:
	bash infra-eval/preflight.sh $(PREFLIGHT_ARGS)

# Reset demo policy overlay and feedback DB (scripts/demo_reset.py is the planned Issue #11 path).
demo-reset:
	$(PYTHON) scripts/demo_reset.py

# Inference-only event-day ingest: make ingest-event FILE=<path> [LABELED=auto].
ingest-event:
	@if [ -z "$(strip $(FILE))" ]; then echo "Usage: make ingest-event FILE=<path> [LABELED=auto]" >&2; exit 2; fi
	$(PYTHON) ml/src/ingest_event.py --file "$(FILE)" --labeled "$(or $(strip $(LABELED)),auto)"

# --- Release (issue #25; see docs/RELEASE.md) -------------------------------

LIVE_SHA_ARGS ?= --readme README.md

# Repo hygiene audit (read-only).
hygiene:
	$(PYTHON) scripts/release/hygiene_audit.py

# Tests for the release tooling.
release-test:
	$(PYTHON) -m pytest scripts/release/tests -q

# Dry-run freeze prechecks and print the tag/Release commands; never tags or publishes.
release-plan:
	bash scripts/release/freeze_release.sh

# Read-only verification of the published tag and Release assets.
release-verify:
	bash scripts/release/verify_release.sh

# README and live /healthz commit sha must match the v1.0-freeze tag.
live-sha:
	$(PYTHON) scripts/release/check_live_sha.py $(LIVE_SHA_ARGS)

# --- Aggregate gate --------------------------------------------------------

# Run repo checks that need no lane code (hooks-check + docs-check + contracts-check).
verify: hooks-check docs-check contracts-check
	@echo "verify: ok"
