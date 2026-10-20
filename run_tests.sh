#!/bin/bash
# run_tests.sh -- build the synthetic case and run every test (no LS-DYNA, no specimen data needed)
set -e
cd "$(dirname "$0")"
CASE=$(mktemp -d)/synthetic_case
python examples/make_synthetic_case.py "$CASE"
export BESO_TEST_CASE="$CASE"
for t in tests/test_*.py; do echo "== $t"; python "$t"; done
echo "all tests passed"
