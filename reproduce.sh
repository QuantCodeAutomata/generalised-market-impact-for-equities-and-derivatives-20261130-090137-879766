#!/usr/bin/env bash
# Reproduce the replication of Meister (2026), "Generalised Market Impact for
# Equities and Derivatives": run the unit tests and every experiment.
set -uo pipefail

python -m pytest -m "not market_data" -q
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
