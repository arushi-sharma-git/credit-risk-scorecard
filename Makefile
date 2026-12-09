.PHONY: setup audit train test lint api dashboard up down

VENV := .venv
ifeq ($(OS),Windows_NT)
	PYTHON := $(VENV)/Scripts/python.exe
	PIP := $(VENV)/Scripts/pip.exe
else
	PYTHON := $(VENV)/bin/python
	PIP := $(VENV)/bin/pip
endif

setup:
	python -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

audit:
	$(PYTHON) -m scorecard.data.audit --config config.yaml

train:
	$(PYTHON) -m scorecard.pipeline --config config.yaml

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src api tests
	$(PYTHON) -m black --check src api tests

api:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	cd dashboard && npm run dev

up:
	docker compose up --build

down:
	docker compose down
