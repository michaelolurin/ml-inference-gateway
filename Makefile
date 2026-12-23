.PHONY: install test lint run compose-up compose-down load-test

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

install:
	python3 -m venv .venv
	$(PIP) install -U pip
	$(PIP) install -e ".[dev]"

test:
	$(PYTHON) -m pytest -v

lint:
	.venv/bin/ruff check src tests scripts

run:
	$(PYTHON) -m uvicorn gateway.main:app --host 0.0.0.0 --port 8080 --reload

compose-up:
	docker compose up --build -d

compose-down:
	docker compose down

load-test:
	$(PYTHON) scripts/load_test.py --url http://127.0.0.1:8080 --requests 200 --concurrency 20
