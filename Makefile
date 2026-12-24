SHELL := /bin/sh
PYTHON ?= python

.PHONY: install-hooks hooks-check docs-check contracts-check verify

install-hooks:
	bash scripts/install-hooks.sh

hooks-check:
	@test "$$(git config --get core.hooksPath)" = ".githooks" || { echo "Hooks not installed. Run: make install-hooks" >&2; exit 1; }
	@echo "hooks: ok (.githooks)"

docs-check:
	@bash scripts/docs-check.sh

contracts-check:
	@$(PYTHON) scripts/check_contracts.py

verify: hooks-check docs-check contracts-check
	@echo "verify: ok"
