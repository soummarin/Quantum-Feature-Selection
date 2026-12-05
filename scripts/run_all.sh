#!/usr/bin/env bash
# Run tests, regenerate + execute all notebooks, verify artifacts. Total ~3-4 minutes on one CPU core.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m unittest discover -s tests -t . -v 2>&1 | tee results/experiment_logs/unit_tests.log
(cd scripts && python3 build_notebooks.py --execute nb01 nb02 nb03 nb04 nb05)
python3 scripts/verify_project.py
