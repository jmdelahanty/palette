# Provider behaviour chain: one LSF job per recording, from sealed task files.
#
# Design: docs/design/2026-10-07-workflow-runner (§4-§5). Run only through
# scripts/palette_flow.sh, which supplies --config runner_config=... and the
# required flags (--retries 0 --keep-going --rerun-triggers mtime --nolock).
#
# Rules for this file (tests/unit/fisheye/test_flow_provider_behavior.py):
# - every output is a sentinel under <flow_root>/provider_behavior/<campaign>/;
#   never a Zarr, a recording or a task path, and never directory();
# - every rule is local: Snakemake runs only on ws1. LSF work happens inside
#   `fisheye.flow.provider_behavior chain`, which submits and waits on NFS
#   evidence;
# - Palette decides done: the step helper writes a sentinel only after the
#   chain's receipt validates on ws1 for the exact sealed task;
# - the runner chooses nothing scientific: sources, run names and parameters
#   are frozen in <tasks_dir>/<recording>.json before this file runs.

import json
import subprocess

RUNNER_CONFIG = config["runner_config"]
with open(RUNNER_CONFIG) as handle:
    FLOW = json.load(handle)
CAMPAIGN = FLOW["flow_root"] + "/provider_behavior/" + FLOW["campaign_id"]
OPS_PY = FLOW["ops_deployment"] + "/scripts/py"
STEP = f"{OPS_PY} -m fisheye.flow.provider_behavior"

_plan = subprocess.run(
    [OPS_PY, "-m", "fisheye.flow.provider_behavior", "plan", "--config", RUNNER_CONFIG],
    capture_output=True, text=True,
)
if _plan.returncode != 0:
    raise WorkflowError(
        f"provider_behavior: plan refused (exit {_plan.returncode}): {_plan.stderr.strip()[-2000:]}"
    )
PLAN = json.loads(_plan.stdout)
if PLAN["campaign_root"] != CAMPAIGN:
    raise WorkflowError(
        f"provider_behavior: plan campaign root {PLAN['campaign_root']} is not {CAMPAIGN}"
    )
for item in PLAN["skipped"]:
    print(f"provider_behavior: not driving {item['recording_id']}: {item['why']}")

localrules: all, chain_recording

wildcard_constraints:
    recording=r"[A-Za-z0-9][A-Za-z0-9._-]*",


rule all:
    input:
        expand(CAMPAIGN + "/{recording}/chain.done.json", recording=PLAN["drive"]),


rule chain_recording:
    output:
        CAMPAIGN + "/{recording}/chain.done.json",
    resources:
        lsf_jobs=1,
    shell:
        "{STEP} chain {wildcards.recording} --config {RUNNER_CONFIG}"
