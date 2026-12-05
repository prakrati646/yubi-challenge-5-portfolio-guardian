PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: run test sweep scale docker clean

# One command: builds a pinned venv, runs the 2-year simulation, then a 10-seed stress sweep (~30 s).
run: $(VENV)/.ready
	PYTHONPATH=src $(BIN)/python -m yubi_pm run --out results
	PYTHONPATH=src $(BIN)/python -m yubi_pm sweep --seeds 10 --out results

$(VENV)/.ready: requirements.txt
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q -r requirements.txt
	touch $@

test: $(VENV)/.ready
	$(BIN)/python -m pytest

sweep: $(VENV)/.ready
	PYTHONPATH=src $(BIN)/python -m yubi_pm sweep --seeds 30 --out results

scale: $(VENV)/.ready  # 10x scale: 500 clients (~15 s)
	PYTHONPATH=src $(BIN)/python -m yubi_pm run --clients 500 --out results/scale

docker:
	docker build -t yubi-pm . && docker run --rm yubi-pm

clean:
	rm -rf $(VENV) results .pytest_cache
