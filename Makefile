PY := .venv/bin/python

.PHONY: install lint format test test-network coverage check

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
