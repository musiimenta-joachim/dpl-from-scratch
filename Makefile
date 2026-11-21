.PHONY: setup test train report

setup:
	python -m venv .venv
	. .venv/bin/activate || true
	pip install --upgrade pip
	pip install -r requirements.txt

test:
	pytest -q

train:
	python -m src.experiments.train_runner

report:
	python -m src.experiments.report
