PYTHON ?= .venv/bin/python
UV     ?= uv

.PHONY: venv data test smoke all slides readme notebooks clean

## Create the virtual environment and install pinned dependencies.
venv:
	$(UV) venv --python 3.12 .venv || python3.12 -m venv .venv
	$(UV) pip install --python $(PYTHON) -r requirements.txt || $(PYTHON) -m pip install -r requirements.txt

## Download the raw dataset and build the cleaned table.
data:
	$(PYTHON) -m src.data

## Run the test suite, including the no-leakage protocol tests.
test:
	$(PYTHON) -m pytest tests/ -v

## Quick sanity check: Random Forest on ECFP, scaffold vs random split (~11 min).
smoke:
	$(PYTHON) -m src.experiment --smoke

## Full study: every split protocol x representation x model, plus all controls.
all:
	$(PYTHON) -m src.run_all --config config.yaml

## Rebuild the defence presentation from results/.
slides:
	$(PYTHON) -m src.make_slides --config config.yaml --author "Кривачев Максим Станиславович, 2 курс"

## Regenerate the results tables inside README.md from results/.
readme:
	$(PYTHON) -m src.make_readme_results --config config.yaml

## Execute both notebooks top to bottom and store their outputs.
notebooks:
	cd notebooks && ../$(PYTHON) -m nbconvert --execute --to notebook --inplace 01_eda.ipynb 02_results.ipynb

clean:
	rm -rf results/*.csv results/figures
