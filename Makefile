SHELL := /bin/bash
VERSION ?= 0.1.0
.DEFAULT_GOAL := help

WITH_VENV = if [ -z "$$VIRTUAL_ENV" ]; then source "$(CURDIR)/mkvenv.sh"; fi

# set COMMIT for tagging
COMMIT ?= HEAD

.PHONY: help clean cscope tag lint test build

help: ## Show available development targets
	@echo "cherry_peak development targets"
	@echo
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_.-]+:.*## / { printf "  %-22s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

clean: ## Remove local virtualenv, caches, tags, and egg-info
	@rm -rf .venv .*_cache .coverage .hypothesis
	@rm -rf dist build review-out
	@rm -f tags cscope.files cscope.out
	@find src -maxdepth 1 -type d -name "*.egg-info" -exec rm -rf {} +
	@find . -type d -name "__pycache__" -exec rm -r {} +

cscope: ## Build cscope and ctags indexes
	find . \( -path ./.venv -o -path ./build -o -path ./dist \) -prune \
		-o -name "*.py" -print > cscope.files
	cscope -b -i cscope.files
	ctags -R --languages=Python .

tag: ## Create a version+timestamp git tag from COMMIT
	@base="$(VERSION)"; \
	commit="$(COMMIT)"; \
	if git rev-parse "$$base" >/dev/null 2>&1; then \
		echo "ERROR: release tag $$base already exists"; \
		exit 1; \
	fi; \
	ts=$$(git show -s --format=%cd --date=format:%Y%m%d%H%M%S "$$commit"); \
	tag="$$base+$$ts"; \
	if git rev-parse "$$tag" >/dev/null 2>&1; then \
		echo "ERROR: tag $$tag already exists"; \
		exit 1; \
	fi; \
	echo "Creating tag $$tag"; \
	git tag -a "$$tag" "$$commit" -m "Release $$tag"

build: ## Build sdist and wheel into dist/
	@$(WITH_VENV); \
	python -m build

lint: ## Run pylint, ruff, and pyright (uses mkvenv.sh when needed)
	@echo
	@echo '========================================================================'
	@echo '  PYLINT'
	@echo '========================================================================'
	@$(WITH_VENV); \
	PYTHONPATH=src pylint src/cherry_peak
	@echo '========================================================================'
	@echo
	@echo '========================================================================'
	@echo '  RUFF'
	@echo '========================================================================'
	@$(WITH_VENV); \
	ruff check src/cherry_peak tests/
	@echo '========================================================================'
	@echo
	@echo '========================================================================'
	@echo '  PYRIGHT'
	@echo '========================================================================'
	@$(WITH_VENV); \
	pyright src/cherry_peak
	@echo '========================================================================'
	@echo
	@echo 'Lint complete.'

test: ## Run the test suite (uses mkvenv.sh when needed)
	@$(WITH_VENV); \
	PYTHONPATH=src python -m pytest --cov=src/cherry_peak --cov-report=term
