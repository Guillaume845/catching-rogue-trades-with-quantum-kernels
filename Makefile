PY ?= python

.PHONY: all test experiments figures animations notebooks

all: test experiments figures animations

test:
	$(PY) -m pytest -q

experiments:
	$(PY) experiments/benchmark.py
	$(PY) experiments/kernel_concentration.py
	$(PY) experiments/vqc_eval.py
	$(PY) experiments/timing.py

figures:
	$(PY) experiments/make_figures.py

animations:
	$(PY) simulation/make_trade_stream.py
	$(PY) simulation/make_vqc_animation.py
	$(PY) simulation/make_preprocessing_animation.py

notebooks:
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
