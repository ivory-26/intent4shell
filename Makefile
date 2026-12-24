SHELL := /bin/sh

.PHONY: install-hooks hooks-check docs-check verify

install-hooks:
	bash scripts/install-hooks.sh

hooks-check:
	@test "$$(git config --get core.hooksPath)" = ".githooks" || { echo "Hooks not installed. Run: make install-hooks" >&2; exit 1; }
	@echo "hooks: ok (.githooks)"

docs-check:
	@bash scripts/docs-check.sh

verify: hooks-check docs-check
	@echo "verify: ok"
