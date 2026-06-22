BIN := $(CURDIR)/.venv/bin

export TABPFN_DISABLE_TELEMETRY := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1
export PATH := $(PATH):/usr/sbin

notebooks run-notebooks: export HF_HUB_OFFLINE := 1

.PHONY: help setup install models hooks lint format notebooks run-notebooks check

help:
	@grep -E '^[a-z-]+:' $(MAKEFILE_LIST) | cut -d: -f1

setup: install models

install:
	uv sync --locked --compile-bytecode

models:
	$(BIN)/python -c "from huggingface_hub import snapshot_download as get; [get(r, revision=v, allow_patterns=f) for r, v, f in [('amazon/chronos-bolt-tiny', '059e58e2d88886bc5254bceb365ffe5c71bcc261', ['config.json', 'model.safetensors']), ('amazon/chronos-bolt-small', '05b69b577bfe378003fc7b347058d99d2273e5f1', ['config.json', 'model.safetensors']), ('amazon/chronos-bolt-base', '474f187018916d39170309b3bd39bf36d39d69e0', ['config.json', 'model.safetensors']), ('google/timesfm-2.0-500m-pytorch', 'dc2443792ce5516872b89b37cf1bc058c3bf0c10', ['config.json', 'model.safetensors']), ('Prior-Labs/TabPFN-v2-reg', '213f8e38ec399a2a385fa46cab6f22b95cd90de8', ['LICENSE.txt', 'tabpfn-v2-regressor.ckpt']), ('amazon/chronos-2', 'e19c427c73837c00b5e932da5fbfede2929677ce', ['config.json', 'model.safetensors']), ('NX-AI/TiRex', 'fa77b31b7813d1a1d971f6cca5f2deb024c016a7', ['LICENSE', 'model.ckpt']), ('google/timesfm-2.5-200m-pytorch', '1d952420fba87f3c6dee4f240de0f1a0fbc790e3', ['config.json', 'model.safetensors'])]]"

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
