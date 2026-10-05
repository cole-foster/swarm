#!/usr/bin/env bash

set -Eeo pipefail
trap 'status=$?; printf "comparison failed at line %s (exit status %s)\n" "$LINENO" "$status" >&2; exit "$status"' ERR

if [[ $# -ne 3 ]]; then
  printf 'Usage: %s PRODUCTION_EXECUTABLE REFERENCE_EXECUTABLE OUTPUT_ROOT\n' "${0##*/}" >&2
  printf 'Set REPETITIONS to control repeats (default: 3).\n' >&2
  exit 2
fi

production_executable=$1
reference_executable=$2
output_root=${3%/}
repetitions=${REPETITIONS:-3}

if [[ ! "$repetitions" =~ ^[1-9][0-9]*$ ]]; then
  printf 'REPETITIONS must be a positive integer\n' >&2
  exit 2
fi
if [[ ! -x "$production_executable" ]]; then
  printf 'Production executable is not executable: %s\n' "$production_executable" >&2
  exit 2
fi
if [[ ! -x "$reference_executable" ]]; then
  printf 'Reference executable is not executable: %s\n' "$reference_executable" >&2
  exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
validator="$script_dir/validate-adaptive-production.sh"

for ((repetition = 1; repetition <= repetitions; ++repetition)); do
  run_dir="$output_root/run-$repetition"
  printf '\n=== Repetition %d/%d: production ===\n' "$repetition" "$repetitions"
  "$validator" "$production_executable" production "$run_dir/production"

  printf '\n=== Repetition %d/%d: reference ===\n' "$repetition" "$repetitions"
  "$validator" "$reference_executable" reference "$run_dir/reference"
done

printf '\nCompleted %d comparison repetition(s). Results: %s\n' \
  "$repetitions" "$output_root"
