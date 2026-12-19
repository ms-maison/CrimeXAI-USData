PY := .venv/bin/python

# xgboost on macOS needs an OpenMP runtime; without Homebrew's libomp, use the one bundled
# with scikit-learn.
ifeq ($(shell uname),Darwin)
export DYLD_FALLBACK_LIBRARY_PATH := $(CURDIR)/.venv/lib/python3.11/site-packages/sklearn/.dylibs
endif

.PHONY: install lint format test test-network coverage check kaggle-token kaggle-check

install:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -e ".[dev]"
	$(PY) -m pre_commit install

lint:
	$(PY) -m ruff check src tests
	$(PY) -m black --check src tests

format:
	$(PY) -m ruff check --fix src tests
	$(PY) -m black src tests

test:
	$(PY) -m pytest

test-network:
	$(PY) -m pytest -m network

coverage:
	$(PY) -m pytest --cov --cov-report=term-missing

check: lint test

kaggle-token:
	@mkdir -p $(HOME)/.kaggle
	@printf "Paste Kaggle API token (input hidden): "; stty -echo 2>/dev/null; read -r token; \
	stty echo 2>/dev/null; echo; \
	[ -n "$$token" ] || { echo "Empty token, nothing saved."; exit 1; }; \
	umask 077; printf '%s' "$$token" > $(HOME)/.kaggle/access_token; \
	echo "Saved to ~/.kaggle/access_token"

kaggle-check:
	.venv/bin/kaggle datasets list -s chicago | head -5
