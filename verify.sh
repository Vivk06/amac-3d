#!/usr/bin/env bash
# Verify the AMAC repository: environment, format, lint, layers, unit tests and cases.
# It starts no case run: the case step runs only the read-only case check, and the few unit
# tests that call adapt() run one iteration in a temporary directory.
#
#   bash verify.sh
#
# Each step writes its full output to <step>.log in a temporary directory whose path it prints first, and prints one PASS or FAIL
# line; a failed step also prints the last 40 lines of its log. Every step runs even when
# an earlier one fails. Exit status is 1 if any step failed, else 0.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
# shellcheck source=activate.sh
source activate.sh || exit 1
log_dir="$(mktemp -d "${TMPDIR:-/tmp}/amac_verify.XXXXXX")" || exit 1
echo "verify logs: $log_dir"
printf 'python: %s\nNUMBA_THREADING_LAYER: %s\n' \
    "$(command -v python)" "${NUMBA_THREADING_LAYER:-<unset>}" > "$log_dir/env.log"

set -u
failed=0

# pass|fail <step> [detail]: print the result line; a failure also prints the log tail.
pass() { echo "PASS $1${2:+ ($2)}"; }
fail() {
    echo "FAIL $1${2:+ ($2)}"
    failed=1
    [ -f "$log_dir/$1.log" ] && tail -n 40 "$log_dir/$1.log"
}

# ── env ──────────────────────────────────────────────────────────────────
py="$(python -c 'import sys; print(sys.executable)' 2>/dev/null)"
if [ "$py" = "$PWD/.venv/bin/python" ] && [ "${NUMBA_THREADING_LAYER:-}" = "tbb" ]; then
    pass env
else
    printf 'python: %s (expected %s)\nNUMBA_THREADING_LAYER: %s (expected tbb)\n' \
        "${py:-<missing>}" "$PWD/.venv/bin/python" "${NUMBA_THREADING_LAYER:-<unset>}" \
        >> "$log_dir/env.log"
    fail env "python or threading layer wrong"
fi

# ── format and lint ──────────────────────────────────────────────────────
if python -m ruff --version > /dev/null 2>&1; then
    for step in format lint; do
        if [ "$step" = format ]; then cmd=(format --check .); else cmd=(check .); fi
        if python -m ruff "${cmd[@]}" > "$log_dir/$step.log" 2>&1; then pass "$step"; else fail "$step"; fi
    done
else
    for step in format lint; do
        echo "ruff missing: bash setup.sh" > "$log_dir/$step.log"
        fail "$step" "ruff missing"
    done
fi

# ── layers ───────────────────────────────────────────────────────────────
if python tools/check_layers.py > "$log_dir/layers.log" 2>&1; then
    pass layers
else
    fail layers
fi

# ── unit tests ───────────────────────────────────────────────────────────
if python -m unittest discover -s tests -t . -p 'test_*.py' -v > "$log_dir/tests.log" 2>&1; then
    ran="$(sed -n 's/^Ran \([0-9]*\) tests\? in.*/\1/p' "$log_dir/tests.log" | tail -n 1)"
    skipped="$(grep -E ' \.\.\. skipped ' "$log_dir/tests.log")"
    nskip=0
    [ -n "$skipped" ] && nskip="$(printf '%s\n' "$skipped" | wc -l)"
    pass tests "${ran:-?} run, $nskip skipped"
    [ -n "$skipped" ] && printf '%s\n' "$skipped" | sed 's/^/    /'
else
    fail tests
fi

# ── cases ────────────────────────────────────────────────────────────────
if python - > "$log_dir/cases.log" 2>&1 <<'PY'
import sys
from pathlib import Path

from run import case

failed, n = False, 0
for path in sorted(Path("cases").glob("*/input/configs/*.toml")):
    try:
        ids = list(case.load(path)["runs"])
    except case.CaseError as exc:
        print(f"FAIL {exc}")
        failed = True
        continue
    for cid in ids:
        cfg, _ = case.resolve(path, cid)
        ok, lines = case.check(cfg)
        print("\n".join(lines))
        failed = failed or not ok
        n += 1
if n == 0:
    print("FAIL no cases found in cases/*/input/configs/*.toml")
    failed = True
print(f"{n} cases")
sys.exit(1 if failed else 0)
PY
then
    pass cases "$(tail -n 1 "$log_dir/cases.log")"
else
    fail cases
fi

# ── summary ──────────────────────────────────────────────────────────────
if [ "$failed" -eq 0 ]; then echo "verify: all steps passed"; else echo "verify: FAILED (logs in $log_dir/)"; fi
exit "$failed"
