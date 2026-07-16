PYTHON ?= /opt/anaconda3/bin/python3

.PHONY: run test clean

run:
	$(PYTHON) run_eval.py

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf .pytest_cache **/__pycache__
