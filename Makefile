# Prefer the project virtualenv when it exists; otherwise use the active Python.
VENV_BIN := $(wildcard .venv/bin)
PYTHON ?= $(if $(VENV_BIN),.venv/bin/python,python3)
PIP ?= $(if $(VENV_BIN),.venv/bin/pip,pip)
STREAMLIT ?= $(if $(VENV_BIN),.venv/bin/streamlit,streamlit)
UVICORN ?= $(if $(VENV_BIN),.venv/bin/uvicorn,uvicorn)
RUFF ?= $(if $(VENV_BIN),.venv/bin/ruff,ruff)

.PHONY: setup data features train evaluate app api test lint pipeline

setup:
	python3 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -e ".[dev]"

data:
	$(PYTHON) -m fraud_xai data

features:
	$(PYTHON) -m fraud_xai features

train: features
	$(PYTHON) -m fraud_xai train

evaluate:
	$(PYTHON) -m fraud_xai evaluate

pipeline:
	$(PYTHON) -m fraud_xai all

app:
	$(STREAMLIT) run src/fraud_xai/dashboard/app.py

api:
	$(UVICORN) fraud_xai.serving.api:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest -q

lint:
	$(RUFF) check src tests
