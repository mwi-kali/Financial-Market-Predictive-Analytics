BIN := $(CURDIR)/.venv/bin

.PHONY: help setup install models hooks lint format notebooks run-notebooks check

help:
	@grep -E '^[a-z-]+:' $(MAKEFILE_LIST) | cut -d: -f1

setup: install models

install:
	uv sync --locked

models:
	$(BIN)/python -c "from huggingface_hub import snapshot_download as get; [get(r, revision=v, allow_patterns=['config.json', 'model.safetensors']) for r, v in [('amazon/chronos-bolt-tiny', '059e58e2d88886bc5254bceb365ffe5c71bcc261'), ('amazon/chronos-bolt-small', '05b69b577bfe378003fc7b347058d99d2273e5f1'), ('amazon/chronos-bolt-base', '474f187018916d39170309b3bd39bf36d39d69e0'), ('google/timesfm-2.0-500m-pytorch', 'dc2443792ce5516872b89b37cf1bc058c3bf0c10')]]"

hooks:
	$(BIN)/pre-commit install

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

notebooks:
	cd notebooks && $(BIN)/jupyter execute --inplace *.ipynb

run-notebooks:
	cd notebooks && $(BIN)/jupyter execute *.ipynb

check: lint run-notebooks
