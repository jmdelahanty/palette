# Generic per-recording chain: one rule drives every step of every chain.
#
# Design: docs/design/2026-10-07-workflow-runner/addendum_2026-12-20_generic_recording_chain.md.
# Run only through scripts/palette_flow.sh, which supplies --config
# runner_config=... and the required flags (--retries 0 --keep-going
# --rerun-triggers mtime --nolock).
#
# Rules for this file (tests/unit/fisheye/test_flow_chain.py):
# - every output is a sentinel under <flow_root>/chains/<chain_id>/<campaign_id>/;
#   never a Zarr, a recording or a task path, and never directory();
# - every rule is local: Snakemake runs only on ws1. LSF work happens inside
#   `fisheye.flow.chain step`, which submits and waits on NFS evidence;
# - Palette decides done: the step helper writes a sentinel only after the
#   step's validator passes on ws1;
# - the runner chooses nothing: which steps exist and what they run comes from
#   the reviewed chain definition, and everything scientific from sealed tasks;
# - a person is never waited on: a recording awaiting a gate is simply not a
#   target of this run.

import json
import subprocess

RUNNER_CONFIG = config["runner_config"]
with open(RUNNER_CONFIG) as handle:
    FLOW = json.load(handle)
CAMPAIGN = FLOW["flow_root"] + "/chains/" + FLOW["chain_id"] + "/" + FLOW["campaign_id"]
OPS_PY = FLOW["ops_deployment"] + "/scripts/py"
STEP = f"{OPS_PY} -m fisheye.flow.chain"

_plan = subprocess.run(
    [OPS_PY, "-m", "fisheye.flow.chain", "plan", "--config", RUNNER_CONFIG],
    capture_output=True, text=True,
)
if _plan.returncode != 0:
    raise WorkflowError(
        f"chain: plan refused (exit {_plan.returncode}): {_plan.stderr.strip()[-2000:]}"
    )
PLAN = json.loads(_plan.stdout)
if PLAN["campaign_root"] != CAMPAIGN:
    raise WorkflowError(f"chain: plan campaign root {PLAN['campaign_root']} is not {CAMPAIGN}")
for item in PLAN["skipped"]:
    print(f"chain: not driving {item['recording_id']}: {item['why']}")
for item in PLAN["awaiting"]:
    print(f"chain: {item['recording_id']} awaits {item['gate']} before {item['step']}: {item['why']}")

localrules: all, chain_step

wildcard_constraints:
    recording=r"[A-Za-z0-9][A-Za-z0-9._-]*",
    step=r"[A-Za-z0-9][A-Za-z0-9._-]*",


rule all:
    input:
        [CAMPAIGN + f"/{item['recording_id']}/{item['step']}.done.json" for item in PLAN["targets"]],


rule chain_step:
    input:
        lambda wildcards: [
            CAMPAIGN + f"/{wildcards.recording}/{need}.done.json"
            for need in PLAN["needs"][wildcards.step]
        ],
    output:
        CAMPAIGN + "/{recording}/{step}.done.json",
    resources:
        lsf_jobs=1,
    shell:
        "{STEP} step {wildcards.recording} {wildcards.step} --config {RUNNER_CONFIG}"
