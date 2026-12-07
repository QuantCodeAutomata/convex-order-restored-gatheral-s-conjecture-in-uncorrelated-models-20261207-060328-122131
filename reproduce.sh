#!/usr/bin/env bash
# Runs the tests and every experiment at the configuration stored in src/config.py (*_RUN values).
set -e
python -m pytest -q
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
