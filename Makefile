.PHONY: all data evaluate train interpret figures notebooks test app

all: data evaluate train figures interpret notebooks test

data:        ## raw xlsx -> curated CSV, references, coverage report
	python -m pyroml.build_dataset
	python -m pyroml.data_report

evaluate:    ## grouped CV of 6 models x 2 tasks, leakage check, UQ calibration (~15 min, GP dominates)
	python -m pyroml.evaluate

train:       ## deployment ensembles + applicability domain -> results/models/
	python -m pyroml.predictor

figures:
	python -m pyroml.report_figures

interpret:   ## SHAP, partial dependence, virtual experiments, optimizer demo
	python -m pyroml.interpret
	python scripts/optimizer_demo.py

notebooks:
	python scripts/make_notebooks.py
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:
	pytest

app:
	streamlit run app/streamlit_app.py
