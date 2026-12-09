#!/usr/bin/env bash
# Build one environment per package version, run that version's suite, write validation/results/.
# Needs Python >= 3.10 (set PY to choose one) and network access to PyPI.
#   validation/run_all.sh                 all versions
#   validation/run_all.sh 0.1.1 0.3.0     only these
# Until 0.2.0 and 0.3.0 are released, they install from this checkout (WSIDRIFT_020_SPEC / WSIDRIFT_030_SPEC override).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-python3}"
ENVS="${WSIDRIFT_ENVS:-$(mktemp -d)}"
OUT="$HERE/results"
mkdir -p "$OUT"
VERSIONS=("$@")
[ ${#VERSIONS[@]} -eq 0 ] && VERSIONS=(0.1.0 0.1.1 main 0.2.0 0.3.0)
SUMMARY="$OUT/summary.md"
{
  echo "# Latest suite results"
  echo
  echo "Run $(date -u +%Y-%m-%d) on $("$PY" --version 2>&1). Source commit: $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown). Simulated data only."
  echo
  echo "| Version | Installed from | Suite | Result |"
  echo "|---|---|---|---|"
} > "$SUMMARY"

run() {   # label install-args suite extra-env source-description [dependencies-to-install-first]
  local label="$1" suite="$3" extra="$4" source="$5"
  local venv="$ENVS/$label"
  [ -x "$venv/bin/python" ] || "$PY" -m venv "$venv" || return 1
  "$venv/bin/python" -m pip install --quiet --disable-pip-version-check pytest ${6:-} >/dev/null
  # shellcheck disable=SC2086
  "$venv/bin/python" -m pip install --quiet --disable-pip-version-check $2 >/dev/null || { echo "install failed: $label"; return 1; }
  local log="$OUT/$label.txt"
  env $extra "$venv/bin/python" -m pytest -p no:cacheprovider --tb=short -q --rootdir="$HERE" "$HERE/$suite" > "$log" 2>&1
  local line; line="$(tail -1 "$log" | sed 's/=//g; s/^ *//; s/ in [0-9.]*s.*$//')"
  echo "| $label | $source | \`$suite\` | $line |" >> "$SUMMARY"
  echo "$label: $line"
}

for v in "${VERSIONS[@]}"; do
  case "$v" in
    # 0.1.0 declares heavy dependencies (Lightning, OpenSlide) it never needs to import; it does need torch.
    0.1.0) run 0.1.0 "--no-deps wsidrift==0.1.0" v0_1_0 X=1 PyPI "numpy scipy scikit-learn pandas torch" ;;
    0.1.1) run 0.1.1 "wsidrift==0.1.1" v0_1_0 X=1 PyPI ;;
    main)  run main "${WSIDRIFT_MAIN_SPEC:-git+https://github.com/athakur569/wsidrift.git@main}" v0_1_0 X=1 "main branch" ;;
    0.2.0) run 0.2.0 "${WSIDRIFT_020_SPEC:--e $ROOT}" v0_2_0 X=1 "${WSIDRIFT_020_SPEC:-this checkout}" ;;
    0.3.0) run 0.3.0 "${WSIDRIFT_030_SPEC:--e $ROOT}" v0_3_0 WSIDRIFT_ANY_VERSION=1 "${WSIDRIFT_030_SPEC:-this checkout}" ;;
    *) echo "unknown version: $v"; exit 2 ;;
  esac
done
echo "Wrote $SUMMARY"
