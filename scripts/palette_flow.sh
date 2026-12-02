#!/usr/bin/env bash
# palette-flow: run or inspect a Palette workflow (docs/design/2026-10-07-workflow-runner).
#
#   scripts/palette_flow.sh run WORKFLOW --config RUNNER.json [snakemake args...]
#   scripts/palette_flow.sh dry-run WORKFLOW --config RUNNER.json
#   scripts/palette_flow.sh status WORKFLOW --config RUNNER.json
#   scripts/palette_flow.sh pin-check intake --config RUNNER.json --to-ops OPS --to-lsf LSF
#
# WORKFLOW is intake or provider_behavior (one chain per recording from sealed
# task files; the job cap is the config's max_concurrent_lsf_jobs).
#
# Snakemake comes from the separate palette-flow conda env (ws1 only); all
# Palette code runs through the config's pinned ops deployment. One controller
# per workflow (per campaign for provider_behavior): a non-blocking flock
# makes overlapping cron ticks exit 0.
set -euo pipefail

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ $# -ge 2 ]] || usage
action="$1"; workflow="$2"; shift 2
case "$workflow" in
  intake|provider_behavior) ;;
  *) echo "unknown workflow: $workflow" >&2; exit 2 ;;
esac
[[ "${1:-}" == "--config" && -n "${2:-}" ]] || usage
config="$(realpath "$2")"; shift 2

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
snakemake="${PALETTE_FLOW_SNAKEMAKE:-$HOME/miniconda3/envs/palette-flow/bin/snakemake}"
flow_root="$("$repo/scripts/py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["flow_root"])' "$config")"
ops_py="$("$repo/scripts/py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["ops_deployment"])' "$config")/scripts/py"

case "$action" in
  status)
    exec "$ops_py" -m "fisheye.flow.$workflow" status --config "$config"
    ;;
  pin-check)
    [[ "$workflow" == "intake" ]] || { echo "pin-check is for intake only" >&2; exit 2; }
    # Before moving the runner to another deployment: refuses (exit 65) while
    # imported deliveries still need older code to register (§5.4).
    exec "$ops_py" -m fisheye.flow.intake pin-check --config "$config" "$@"
    ;;
  run|dry-run)
    case "$workflow" in
      intake)
        controller_dir="$flow_root/controller"
        lock="$flow_root/controller/$workflow.lock"
        capacity=(--cores 8 --resources lsf_jobs=4 registry_writer=1)
        ;;
      provider_behavior)
        # The validated config owns these: Snakemake's directory (never
        # intake's), the per-campaign lock, and the concurrent LSF job cap.
        settings="$("$ops_py" -m fisheye.flow.provider_behavior controller --config "$config")"
        mapfile -t controller <<<"$settings"
        [[ ${#controller[@]} -eq 3 && "${controller[2]}" =~ ^[1-9][0-9]*$ ]] \
          || { echo "unusable controller settings for $workflow: $settings" >&2; exit 2; }
        controller_dir="${controller[0]}"
        lock="${controller[1]}"
        capacity=(--cores "${controller[2]}" --resources "lsf_jobs=${controller[2]}")
        ;;
    esac
    mkdir -p "$controller_dir" "$(dirname "$lock")"
    exec 9>"$lock"
    if ! flock -n 9; then
      echo "$(date -Is) $workflow: another controller is running; exiting" >&2
      exit 0
    fi
    extra=()
    [[ "$action" == "dry-run" ]] && extra+=(--dry-run)
    echo "$(date -Is) $workflow: controller start (config $config)" >&2
    "$snakemake" \
      --snakefile "$repo/workflows/$workflow.smk" \
      --directory "$controller_dir" \
      --config "runner_config=$config" \
      "${capacity[@]}" \
      --retries 0 --keep-going --rerun-triggers mtime --nolock \
      --printshellcmds \
      "${extra[@]}" "$@"
    ;;
  *) usage ;;
esac
