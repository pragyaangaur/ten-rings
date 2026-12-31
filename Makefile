PYTHON ?= .venv/bin/python
export MPLCONFIGDIR := $(CURDIR)/.mpl

.PHONY: test data figures paper source reproduce

test:
	$(PYTHON) -m pytest -q

data:
	$(PYTHON) study.py
	$(PYTHON) activation.py
	$(PYTHON) checks.py

figures:
	XDG_CACHE_HOME="$(CURDIR)/tmp/cache" $(PYTHON) figures.py

paper:
	mkdir -p output/pdf
	tectonic $(TECTONIC_FLAGS) --outdir output/pdf paper/ten-rings.tex

source:
	mkdir -p output
	cd paper && COPYFILE_DISABLE=1 tar -czf ../output/ten-rings-source.tar.gz ten-rings.tex figures/*.pdf

reproduce:
	$(MAKE) data
	$(MAKE) test
	$(MAKE) figures
	$(MAKE) paper
	$(MAKE) source

.PHONY: verify
verify:
	$(PYTHON) verification/limits.py
	$(PYTHON) verification/recalculate.py
	$(PYTHON) verification/report.py
	$(PYTHON) verification/brackets.py
