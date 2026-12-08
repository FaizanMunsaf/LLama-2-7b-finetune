PY ?= python
CONFIG ?= configs/default.yaml
ADAPTER ?= results/Llama-2-7b-chat-finetune-test
PROMPT ?= What is the structure of the 5 day bootcamp?

.PHONY: install dev train infer eval test lint

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

dev:
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .

train:
	$(PY) -m llama2_qlora.train --config $(CONFIG)

infer:
	$(PY) -m llama2_qlora.infer --config $(CONFIG) --adapter $(ADAPTER) --prompt "$(PROMPT)"

eval:
	$(PY) -m llama2_qlora.evaluate --config $(CONFIG) --adapter $(ADAPTER)

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests
