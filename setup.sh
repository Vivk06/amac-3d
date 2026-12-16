#!/usr/bin/env bash
# One-time environment setup for AMAC.
#
# Builds the virtual environment (.venv/) from the pinned dependency groups of
# pyproject.toml (engine, analysis, dev), checks it, and, with --egads, also
# downloads the ESP prebuilt tarball from the MIT ESP site, extracts it into the
# repo, runs the vendor setup, and verifies that pyEGADS imports from the venv.
# The tarball comes from https://acdl.mit.edu/ESP/PreBuilts/ (current release) or,
# failing that, https://acdl.mit.edu/ESP/archive/ (older releases), and is
# cached in downloads/.
#
# Usage:
#   bash setup.sh                         # create or reuse .venv, install pins, check
#   bash setup.sh --egads                 # the same, then install and verify ESP/EGADS
#   bash setup.sh --egads --force         # re-download the tarball, re-extract over ESP129/
#   bash setup.sh --recreate-venv         # delete .venv/ and build it again
#   bash setup.sh --python /path/to/python3.14   # base interpreter for a new .venv
#   ESP_VERSION=129 bash setup.sh --egads # ESP release number (default: 129)
#
# After setup:
#   source activate.sh
#
# Nothing is persisted outside .venv/, ESP129/ and downloads/: every path
# derives from this script's location, so moving the repo does not require
# re-running setup. The pip output of each run is in .venv/setup_pip.log.
#
# Exit codes: 0 ok, 1 usage, 2 missing prerequisite, 3 setup failure
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Output helpers ──────────────────────────────────────────────────────
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    C_GREEN=$'\033[32m'; C_RED=$'\033[31m'; C_YELLOW=$'\033[33m'; C_BOLD=$'\033[1m'; C_OFF=$'\033[0m'
else
    C_GREEN=""; C_RED=""; C_YELLOW=""; C_BOLD=""; C_OFF=""
fi

STEP=0
TOTAL=4
step() { STEP=$((STEP + 1)); printf '\n%s[%d/%d] %s%s\n' "$C_BOLD" "$STEP" "$TOTAL" "$1" "$C_OFF"; }
ok()   { printf '  %s✓%s %s\n' "$C_GREEN" "$C_OFF" "$*"; }
bad()  { printf '  %s✗%s %s\n' "$C_RED" "$C_OFF" "$*"; }
skip() { printf '  %s-%s skipped: %s\n' "$C_YELLOW" "$C_OFF" "$*"; }
note() { printf '  %s\n' "$*"; }
warn() { printf '  %sWARNING:%s %s\n' "$C_YELLOW" "$C_OFF" "$*" >&2; }
die()  { bad "$*" >&2; exit 3; }
need() { bad "$*" >&2; exit 2; }

usage() {
    cat <<'EOF'
setup.sh [OPTIONS]

  --python PATH     Base interpreter for a new .venv (default: python3.14, then python3;
                    must be CPython 3.14.x on Linux x86-64)
  --recreate-venv   Delete .venv/ and build it again
  --egads           Also install and verify ESP/EGADS
  --force           With --egads: re-download the tarball and re-extract over an existing ESP dir
  -h, --help        Show this help

Environment:
  ESP_VERSION       ESP release number (default: 129)
EOF
}

# ── CLI parsing ─────────────────────────────────────────────────────────
PY_ARG=""
RECREATE=0
EGADS=0
FORCE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --python)
            if [ $# -lt 2 ]; then
                echo "ERROR: --python needs a path" >&2; usage >&2; exit 1
            fi
            PY_ARG="$2"; shift ;;
        --recreate-venv) RECREATE=1 ;;
        --egads)         EGADS=1 ;;
        --force)         FORCE=1 ;;
        -h|--help)       usage; exit 0 ;;
        *)  echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
    shift
done

if [ "$FORCE" -eq 1 ] && [ "$EGADS" -eq 0 ]; then
    echo "ERROR: --force needs --egads" >&2; usage >&2; exit 1
fi
[ "$EGADS" -eq 1 ] && TOTAL=6

ESP_VERSION="${ESP_VERSION:-129}"
ESP_DIR="$REPO/ESP${ESP_VERSION}"
ESP_ROOT="$ESP_DIR/EngSketchPad"   # NOT $ESP_DIR: ESP_ROOT is the EngSketchPad subdirectory
VENV="$REPO/.venv"
VPY="$VENV/bin/python"
PIP_LOG="$VENV/setup_pip.log"
CASROOT=""

esp_installed() {
    _ESP_SKIP_REASON=""
    if [ ! -f "$ESP_ROOT/lib/libegads.so" ]; then
        _ESP_SKIP_REASON="libegads.so not found at $ESP_ROOT/lib"
        return 1
    fi
    if [ ! -f "$ESP_ROOT/lib/libocsm.so" ]; then
        _ESP_SKIP_REASON="libocsm.so not found at $ESP_ROOT/lib"
        return 1
    fi
    if [ ! -d "$ESP_ROOT/pyESP" ]; then
        _ESP_SKIP_REASON="pyESP not found at $ESP_ROOT/pyESP"
        return 1
    fi
    return 0
}

# Resolve CASROOT from the extracted OpenCASCADE directory (empty when absent).
resolve_casroot() {
    local dirs=( "$ESP_DIR"/OpenCASCADE-* )
    CASROOT="${dirs[0]}"
    [ -d "$CASROOT" ] || CASROOT=""
}

# Exit 0 when the interpreter is CPython 3.14.x.
is_py314() {
    "$1" -I -c '
import sys
sys.exit(0 if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 14) else 1)
' &>/dev/null
}

py_version() {
    "$1" -I -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])'
}

echo "=== AMAC setup ==="
note "Repo:            $REPO"
note "Virtual env:     $VENV"
if [ "$EGADS" -eq 1 ]; then
    note "ESP version:     $ESP_VERSION"
    note "Force:           $FORCE"
fi

# ── 1. Interpreter ──────────────────────────────────────────────────────
step "Interpreter"

if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
    need "Linux x86-64 required (found $(uname -s) $(uname -m))."
fi
ok "platform Linux x86-64"

if [ "$EGADS" -eq 1 ]; then
    if ! command -v tar &>/dev/null; then
        need "tar not found on PATH."
    fi
    if ! command -v wget &>/dev/null && ! command -v curl &>/dev/null; then
        need "neither wget nor curl found on PATH."
    fi
    ok "tar, wget/curl"
fi

REUSE=0
if [ -d "$VENV" ] && [ "$RECREATE" -eq 0 ]; then
    REUSE=1
fi

PY=""
if [ "$REUSE" -eq 1 ]; then
    skip "base interpreter not needed, reusing $VENV"
    [ -z "$PY_ARG" ] || note "--python $PY_ARG is ignored: an existing .venv is reused (--recreate-venv rebuilds it)"
else
    if [ -n "$PY_ARG" ]; then
        PY="$PY_ARG"
    elif command -v python3.14 &>/dev/null; then
        PY="$(command -v python3.14)"
    elif command -v python3 &>/dev/null; then
        PY="$(command -v python3)"
    else
        need "no python3.14 or python3 on PATH (use --python PATH)."
    fi
    if [ ! -x "$PY" ] && ! command -v "$PY" &>/dev/null; then
        need "base interpreter not found or not executable: $PY"
    fi
    if ! is_py314 "$PY"; then
        need "base interpreter must be CPython 3.14.x: $PY"
    fi
    ok "base interpreter $PY ($(py_version "$PY"))"
fi

# ── 2. Virtual environment ──────────────────────────────────────────────
step "Virtual environment"

if [ "$RECREATE" -eq 1 ] && [ -d "$VENV" ]; then
    note "Removing $VENV (--recreate-venv)"
    rm -rf "$VENV"
fi
if [ "$REUSE" -eq 0 ]; then
    note "Creating $VENV"
    "$PY" -m venv "$VENV" || die "venv creation failed: $PY -m venv $VENV"
fi

if ! is_py314 "$VPY"; then
    if [ "$REUSE" -eq 1 ]; then
        bad "existing $VENV is not a working CPython 3.14 venv" >&2
        echo "       Re-run with:  bash setup.sh --recreate-venv" >&2
        exit 2
    fi
    die "new venv does not report CPython 3.14.x: $VPY"
fi
if [ "$REUSE" -eq 1 ]; then
    ok "reusing $VENV ($(py_version "$VPY"))"
else
    ok "created $VENV ($(py_version "$VPY"))"
fi

# ── 3. Pinned packages ──────────────────────────────────────────────────
step "Pinned packages"

: > "$PIP_LOG"
note "pip output: $PIP_LOG"
pip_failed=0
{
    cd "$REPO" \
        && "$VPY" -m pip install --upgrade pip \
        && "$VPY" -m pip install --group engine --group analysis --group dev
} >>"$PIP_LOG" 2>&1 || pip_failed=1
if [ "$pip_failed" -eq 1 ]; then
    bad "pip install failed; last 20 lines of $PIP_LOG:" >&2
    tail -n 20 "$PIP_LOG" >&2
    exit 3
fi
ok "groups engine, analysis, dev installed from pyproject.toml"

# ── 4. Checks ───────────────────────────────────────────────────────────
step "Checks"

FAILS=0
fail_check() { bad "$*"; FAILS=$((FAILS + 1)); }

if is_py314 "$VPY"; then
    ok "python $(py_version "$VPY")"
else
    fail_check "python is not CPython 3.14.x"
fi

if out="$("$VPY" -I -c '
import numpy, numba, llvmlite, matplotlib, scipy
print(numba.__version__)
' 2>&1)"; then
    ok "imports numpy, numba, llvmlite, matplotlib, scipy (numba $out)"
else
    fail_check "import check failed: $(printf '%s' "$out" | tail -n 1)"
fi

tbb_ver="$("$VPY" -I -c '
import ctypes, sys
try:
    print(ctypes.CDLL(sys.argv[1]).TBB_runtime_interface_version())
except Exception:
    pass
' "$VENV/lib/libtbb.so.12" 2>/dev/null || true)"
if [ "${tbb_ver:-0}" -ge 12060 ] 2>/dev/null; then
    ok "tbb interface $tbb_ver"
else
    fail_check "tbb interface ${tbb_ver:-none} in $VENV/lib/libtbb.so.12 (needs >= 12060)"
fi

if out="$("$VPY" -m ruff --version 2>&1)"; then
    ok "$out"
else
    fail_check "ruff does not run: $(printf '%s' "$out" | tail -n 1)"
fi

if out="$("$VPY" -m pip check 2>&1)"; then
    ok "pip check: no broken requirements"
else
    fail_check "pip check: $(printf '%s' "$out" | tail -n 1)"
fi

if [ "$FAILS" -ne 0 ]; then
    echo "" >&2
    echo "  $FAILS check(s) failed. pip log: $PIP_LOG" >&2
    exit 3
fi

# ── 5. ESP download and extract (--egads) ───────────────────────────────
if [ "$EGADS" -eq 1 ]; then
    step "ESP download and extract"
    note "ESP_ROOT:        $ESP_ROOT"

    if esp_installed && [ "$FORCE" -eq 0 ]; then
        skip "ESP verified at $ESP_ROOT"
    else
        if [ "$FORCE" -eq 1 ]; then
            note "REBUILD: --force requested"
        else
            note "NOT USABLE: ${_ESP_SKIP_REASON:-unknown}"
        fi

        DOWNLOADS_DIR="$REPO/downloads"
        ESP_TARBALL="$DOWNLOADS_DIR/ESP${ESP_VERSION}-linux-x86_64.tgz"
        ESP_URLS=(
            "https://acdl.mit.edu/ESP/PreBuilts/ESP${ESP_VERSION}-linux-x86_64.tgz"
            "https://acdl.mit.edu/ESP/archive/ESP${ESP_VERSION}-linux-x86_64.tgz"
        )

        mkdir -p "$DOWNLOADS_DIR"
        if [ "$FORCE" -eq 0 ] && [ -f "$ESP_TARBALL" ] && tar tzf "$ESP_TARBALL" &>/dev/null; then
            note "Using cached tarball: $ESP_TARBALL"
        else
            rm -f "$ESP_TARBALL" "$ESP_TARBALL.part"
            ESP_DOWNLOADED=0
            for ESP_URL in "${ESP_URLS[@]}"; do
                note "Downloading $ESP_URL ..."
                if { command -v wget &>/dev/null && wget -q -O "$ESP_TARBALL.part" "$ESP_URL"; } || \
                   { command -v curl &>/dev/null && curl -fsSL -o "$ESP_TARBALL.part" "$ESP_URL"; }; then
                    ESP_DOWNLOADED=1
                    break
                fi
                rm -f "$ESP_TARBALL.part"
                note "not available: $ESP_URL"
            done
            if [ "$ESP_DOWNLOADED" -eq 0 ]; then
                die "Failed to download ESP${ESP_VERSION}-linux-x86_64.tgz from PreBuilts/ or archive/ at https://acdl.mit.edu/ESP/"
            fi
            mv -f "$ESP_TARBALL.part" "$ESP_TARBALL"
            if ! tar tzf "$ESP_TARBALL" &>/dev/null; then
                rm -f "$ESP_TARBALL"
                die "Downloaded tarball is corrupt (removed): $ESP_TARBALL"
            fi
        fi

        if [ "$FORCE" -eq 1 ]; then
            note "Removing existing ESP${ESP_VERSION}/ (--force)..."
            rm -rf "$ESP_DIR"
        fi
        note "Extracting to $REPO/ ..."
        tar xzf "$ESP_TARBALL" -C "$REPO"
        [ -d "$ESP_DIR" ] || die "Extraction did not produce $ESP_DIR"
        ok "extracted $ESP_DIR"

        # Vendor setup (generates ESPenv.sh).
        if [ -f "$ESP_DIR/setup.sh" ]; then
            # The vendor setup.sh writes launchers to ~/Desktop and installs ESP's
            # own Python (Python-3.12.10), which AMAC never puts on PATH.
            (cd "$ESP_DIR" && bash setup.sh) 2>&1 | tail -5 \
                || warn "Vendor setup.sh returned non-zero; verification below decides."
            ok "vendor setup complete"
        elif [ -f "$ESP_ROOT/ESPenv.sh" ]; then
            note "ESPenv.sh already exists (no vendor setup.sh found)."
        else
            warn "Neither setup.sh nor ESPenv.sh found; you may need to configure ESP manually."
        fi
    fi

    resolve_casroot

    _check_path() {
        local label="$1" path="$2"
        if [ -e "$path" ]; then
            ok "$(printf '%-22s %s' "$label" "found")"
        else
            die "$label not found at ${path:-<unresolved>}"
        fi
    }

    _check_path "EngSketchPad"   "$ESP_ROOT"
    _check_path "OpenCASCADE"    "$CASROOT"
    _check_path "libegads.so"    "$ESP_ROOT/lib/libegads.so"
    _check_path "libocsm.so"     "$ESP_ROOT/lib/libocsm.so"
    _check_path "pyESP/pyEGADS"  "$ESP_ROOT/pyESP/pyEGADS"
    _check_path "pyESP/pyOCSM"   "$ESP_ROOT/pyESP/pyOCSM"

    # ── 6. pyEGADS import check ─────────────────────────────────────────
    step "pyEGADS import check"

    EGADS_CHECK="$(cat <<'PYEOF'
import sys
print(f'  Python:          {sys.version}')
print(f'  Executable:      {sys.executable}')

# Verify pyEGADS
from pyEGADS import egads
ctx = egads.Context()
print(f'  pyEGADS:         OK (Context created)')

# Verify pyOCSM
try:
    import pyOCSM
    print(f'  pyOCSM:          OK')
except ImportError as e:
    print(f'  pyOCSM:          SKIPPED ({e})')

# Test basic EGADS operation: create a box and query topology
box = ctx.makeSolidBody(egads.BOX, data=[0, 0, 0, 1, 1, 1])
faces = box.getBodyTopos(egads.FACE)
print(f'  EGADS box test:  {len(faces)} faces (expected 6)')
if len(faces) != 6:
    sys.exit(1)

# Test EG_invEvaluate on a face
face = faces[0]
uv, xyz_out = face.invEvaluate([0.5, 0.5, 0.0])
print(f'  invEvaluate:     OK (uv={uv}, xyz={xyz_out})')
print()
print('  All EGADS checks passed.')
PYEOF
)"

    # Only ESP paths are visible to the interpreter: no inherited PYTHONPATH,
    # no user site-packages, no PYTHONHOME.
    IMPORT_OK=0
    env -u PYTHONHOME \
    ESP_ROOT="$ESP_ROOT" \
    CASROOT="$CASROOT" \
    LD_LIBRARY_PATH="$CASROOT/lib:$ESP_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    PYTHONPATH="$ESP_ROOT/pyESP:$ESP_ROOT/lib" \
    PYTHONNOUSERSITE=1 \
    "$VPY" -c "$EGADS_CHECK" 2>&1 && IMPORT_OK=1

    if [ "$IMPORT_OK" -ne 1 ]; then
        echo ""
        echo "  pyEGADS import or basic operation FAILED."
        echo "  Check LD_LIBRARY_PATH and ESP_ROOT."
        echo ""
        echo "  Debug with:"
        echo "    source activate.sh"
        echo "    python -c 'from pyEGADS import egads; print(\"ok\")'"
        echo ""
        die "pyEGADS verification failed."
    fi
    ok "pyEGADS import and basic operations"
fi

# ── Summary ─────────────────────────────────────────────────────────────
echo ""
echo "=== Setup complete ==="
note "venv:            $VENV"
note "Python:          $(py_version "$VPY")"
note "pip log:         $PIP_LOG"
if [ "$EGADS" -eq 0 ] && esp_installed; then
    resolve_casroot
fi
if [ -n "$CASROOT" ] && esp_installed; then
    note "ESP_ROOT:        $ESP_ROOT"
    note "CASROOT:         $CASROOT"
else
    note "ESP/EGADS:       not installed (bash setup.sh --egads)"
fi
echo ""
note "Next step:"
note "  source activate.sh"
echo ""
