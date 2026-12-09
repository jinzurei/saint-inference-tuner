PYTHON ?= python3

.PHONY: test figures figures-check regime-day regime-day-check

test:
	$(PYTHON) -m unittest discover -s tests

# Regenerate figures/crossover.png and figures/top-decode-bars.png from figures/data/crossover.csv (needs matplotlib: pip install matplotlib).
# figures/architecture.svg is hand-authored and is not generated.
figures:
	$(PYTHON) figures/make_figures.py

# Standard library only: confirm the committed PNGs (crossover.png and top-decode-bars.png) were made from the current data and chart settings.
figures-check:
	$(PYTHON) figures/make_figures.py --check

# Regime-day figure. Once 3 or more full live days from 2026-12-09 exist, one command makes it:
#   make regime-day DAY=YYYY-MM-DD OBSERVER_DIR=/path/to/observer/data
# It writes figures/data/regime-day.csv (sanitized) and figures/regime-day.png, and refuses a day that is not a
# candidate (2026-12-08 is excluded by decision; a partial day is not full). Add SMOKE=1 for a marked smoke test,
# which writes smoke/SMOKE-regime-day.csv and smoke/SMOKE-regime-day.png instead.
regime-day:
	@test -n "$(DAY)" -a -n "$(OBSERVER_DIR)" || { echo "usage: make regime-day DAY=YYYY-MM-DD OBSERVER_DIR=PATH [SMOKE=1]"; exit 2; }
	@if [ "$(SMOKE)" = "1" ]; then \
	  mkdir -p smoke && \
	  $(PYTHON) figures/extract_regime_day.py --observer-dir "$(OBSERVER_DIR)" --day "$(DAY)" --out smoke/regime-day.csv --smoke && \
	  $(PYTHON) figures/make_figures.py --regime-day --data smoke/SMOKE-regime-day.csv --out smoke/SMOKE-regime-day.png --smoke; \
	else \
	  $(PYTHON) figures/extract_regime_day.py --observer-dir "$(OBSERVER_DIR)" --day "$(DAY)" --out figures/data/regime-day.csv && \
	  $(PYTHON) figures/make_figures.py --regime-day; \
	fi

# Standard library only: confirm figures/regime-day.png was made from the current regime-day.csv and chart settings.
regime-day-check:
	$(PYTHON) figures/make_figures.py --check-regime-day
