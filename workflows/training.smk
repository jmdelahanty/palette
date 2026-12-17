# Cluster training: train each planned run on LSF inside the pinned image, then
# register it on ws1 as awaiting_promotion.
#
# Design: docs/design/2026-11-17-cluster-training. Run only through
# scripts/palette_flow.sh, which supplies --config runner_config=... and the
# required flags (--retries 0 --keep-going --rerun-triggers mtime --nolock).
#
# Plans are written by the operator (`fisheye.flow.training plan`), never by
# this file; the graph only drives existing plans.
#
# Rules for this file (tests/unit/fisheye/test_flow_training.py):
# - every output is a sentinel under <flow_root>/training/<plan_id>/; never a
#   model, a Zarr, a registry or a dataset path, and never directory();
# - every rule is local: Snakemake runs only on ws1. LSF work happens inside
#   `fisheye.flow.training train`, which submits and waits on NFS evidence;
# - Palette decides done: train.done.json is written only from a receipt that
#   verifies against the plan, register.done.json only after the publication.

import json
from pathlib import Path

RUNNER_CONFIG = config["runner_config"]
with open(RUNNER_CONFIG) as handle:
    FLOW = json.load(handle)
TRAINING = FLOW["flow_root"] + "/training"
OPS_PY = FLOW["ops_deployment"] + "/scripts/py"
STEP = f"{OPS_PY} -m fisheye.flow.training"

PLANS = sorted(
    path.parent.name
    for path in Path(TRAINING).glob("*/plan.json")
    if not (path.parent / "register.done.json").exists()
)

localrules: all, train_run, register_run


rule all:
    input:
        expand(TRAINING + "/{plan}/register.done.json", plan=PLANS),


rule train_run:
    output:
        TRAINING + "/{plan}/train.done.json",
    resources:
        lsf_jobs=1,
    shell:
        "{STEP} train {wildcards.plan} --config {RUNNER_CONFIG}"


rule register_run:
    input:
        TRAINING + "/{plan}/train.done.json",
    output:
        TRAINING + "/{plan}/register.done.json",
    resources:
        registry_writer=1,
    shell:
        "{STEP} register {wildcards.plan} --config {RUNNER_CONFIG}"
