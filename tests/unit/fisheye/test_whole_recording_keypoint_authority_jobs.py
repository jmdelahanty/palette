"""Keypoint bundle activation and coordinate-successor job commands.

Real-Zarr where the repository has fixtures for it: a sealed four-member
keypoint-v2 chain is published into a temporary analysis store and activated
through the production activation command.  The successor's own publication
needs a sealed-geometry crop with its refined-detection source, which no unit
fixture provides; its success path is exercised at the command boundary with
the library calls spied, and the real inspection is shown to stop the job
before any write.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from fisheye.cluster.keypoints import recording_authority as mod
from fisheye.cluster.subject_masks import recording as recording_mod
from fisheye.shared.model_input_transform import ModelInputTransform
from fisheye.shared.pose_model_schema_binding import (
    build_explicit_pose_model_schema_binding,
)
from fisheye.shared.run_provenance import build_run_provenance
from fisheye.shared.zarr.clipped_keypoint_finalization import (
    publish_selector_ineligible_clipped_keypoint_chain,
)
from fisheye.shared.zarr.keypoint_bundle_activation import (
    KEYPOINT_BUNDLE_AUTHORITY_ATTR,
    KEYPOINT_BUNDLE_AUTHORITY_GENERATION_ATTR,
    KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR,
)
from fisheye.shared.zarr.keypoint_bundle_production_publication import (
    publish_keypoint_v2_production_candidate_chain,
)
from fisheye.shared.zarr.keypoint_manifest import KeypointPreprocessingReference
from fisheye.shared.zarr.keypoint_publication_mode import (
    KEYPOINT_PUBLICATION_MODE_PRODUCTION_CANDIDATE,
    KeypointChainPublicationDispositions,
    KeypointPublicationDisposition,
)
from fisheye.shared.zarr.refined_keypoint_manifest import (
    initial_refined_keypoint_snapshot_identity,
)
from fisheye.shared.zarr_helpers import consolidate_metadata_capture_expected_warnings
from fisheye.shared.zarr_run_completion import (
    COMPLETION_EPOCH_STRICT,
    RUN_COMPLETION_STATUS_ATTR,
    RUN_STATUS_COMPLETE,
)
from fisheye.utils import publish_keypoint_coordinate_successor as successor_cli
from tests.unit.fisheye import test_clipped_keypoint_finalization as clipped_fixture

MODEL_BYTES = b"whole-recording-keypoint-model"
_FIXTURE_PREPROCESSING = clipped_fixture._preprocessing


def _names(label: str) -> dict[str, str]:
    return {
        "raw": f"keypoints_{label}",
        "quality": f"keypoint_quality_{label}",
        "refined": f"refined_keypoints_{label}",
        "body_frame": f"body_frame_{label}",
        "successor": f"keypoints_coordinate_successor_{label}",
    }


def _binding() -> dict[str, object]:
    return build_explicit_pose_model_schema_binding(
        model_sha256=hashlib.sha256(MODEL_BYTES).hexdigest(),
        assertion_id="selector_ineligible_yolo_canary",
        skeleton_id="sleepyfish_three_point_v1",
        model_kpt_shape=[3, 3],
        keypoint_labels=["swim_bladder", "eye_left", "eye_right"],
        edges=[[0, 1], [0, 2], [1, 2]],
    )


def _preprocessing() -> KeypointPreprocessingReference:
    base = _FIXTURE_PREPROCESSING()
    transform = ModelInputTransform(
        name="identity",
        native_height=20,
        native_width=20,
        model_height=20,
        model_width=20,
    )
    return KeypointPreprocessingReference(
        profile_id=base.profile_id,
        profile_version=base.profile_version,
        input_mode=base.input_mode,
        document={
            **base.document,
            "model_input_transform": transform.to_attrs(),
            "model_input_mode": "numpy-list",
        },
    )


def _publish_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    label: str,
    owner_seed: str,
    archive: Path | None = None,
) -> tuple[Path, str]:
    """Publish one sealed selector-ineligible four-member chain into a store."""

    monkeypatch.setattr(clipped_fixture, "_pose_binding", _binding)
    monkeypatch.setattr(clipped_fixture, "_preprocessing", _preprocessing)
    monkeypatch.setattr(
        "fisheye.shared.zarr.clipped_keypoint_finalization."
        "validate_crop_geometry_shadow_publication",
        lambda publication: (),
    )
    crop = clipped_fixture._crop(tmp_path)
    names = _names(label)
    identity = initial_refined_keypoint_snapshot_identity(
        recording_identity="keypoint_v2_canary",
        lineage_id="33333333-3333-4333-8333-333333333333",
        snapshot_id="44444444-4444-4444-8444-444444444444",
    )
    provenance = build_run_provenance(
        command="pytest whole-recording keypoint authority jobs",
        params={"selector_activation": "deferred"},
        input_run_ids={"crop": crop.run_id},
        cwd=Path.cwd(),
    )

    def disposition(owner: str) -> KeypointPublicationDisposition:
        return KeypointPublicationDisposition(
            mode=KEYPOINT_PUBLICATION_MODE_PRODUCTION_CANDIDATE,
            publication_owner_uuid=owner,
            run_provenance=provenance,
        )

    chain = publish_selector_ineligible_clipped_keypoint_chain(
        crop,
        clipped_fixture._clip_results(crop),
        pose_model_schema_binding=_binding(),
        preprocessing=_preprocessing(),
        bundle_root=tmp_path / f"production_{label}",
        raw_run_id=names["raw"],
        quality_run_id=names["quality"],
        refined_run_id=names["refined"],
        body_frame_run_id=names["body_frame"],
        refined_identity=identity,
        created_by="pytest",
        dispositions=KeypointChainPublicationDispositions(
            raw=disposition(owner_seed * 32),
            quality=disposition(chr(ord(owner_seed) + 1) * 32),
            refined=disposition(chr(ord(owner_seed) + 2) * 32),
            body_frame=disposition(chr(ord(owner_seed) + 3) * 32),
        ),
    )
    if archive is None:
        archive = tmp_path / "analysis.zarr"
        root = zarr.open_group(str(archive), mode="w", zarr_format=3)
        crop_parent = root.create_group("crop_runs")
        crop_parent.attrs["palette_completion_epoch"] = COMPLETION_EPOCH_STRICT
        crop_run = crop_parent.create_group(crop.run_id)
        for name, values in crop.arrays.items():
            crop_run.create_array(name, data=np.asarray(values))
        crop_run.attrs.update(
            {
                "status": "complete",
                "stage_selector_eligible": False,
                "production_candidate": True,
                RUN_COMPLETION_STATUS_ATTR: RUN_STATUS_COMPLETE,
                "run_manifest": crop.manifest,
            }
        )
        consolidate_metadata_capture_expected_warnings(archive)
    publish_keypoint_v2_production_candidate_chain(analysis_zarr=archive, chain=chain)
    return archive, crop.run_id


def _member_argv(archive: Path, crop_run: str, label: str) -> list[str]:
    names = _names(label)
    return [
        "--analysis-zarr",
        str(archive),
        "--crop-run",
        crop_run,
        "--raw-run",
        names["raw"],
        "--quality-run",
        names["quality"],
        "--refined-run",
        names["refined"],
        "--body-frame-run",
        names["body_frame"],
    ]


def _activate(
    tmp_path: Path,
    archive: Path,
    crop_run: str,
    label: str,
    *,
    tag: str,
    replace: str | None = None,
) -> tuple[int, dict]:
    out = tmp_path / "run" / "activation"
    argv = [
        "activation",
        *_member_argv(archive, crop_run, label),
        "--plan-json",
        str(out / f"{tag}.plan.json"),
        "--apply-json",
        str(out / f"{tag}.apply.json"),
        "--job-json",
        str(out / f"{tag}.job.json"),
        "--plan-id",
        "plan_test",
        "--job-key",
        f"keypoint_bundle_activation:{tag}",
    ]
    if replace is not None:
        argv.extend(["--replace-active-raw-run", replace])
    status = mod.main(argv)
    return status, json.loads((out / f"{tag}.job.json").read_text(encoding="utf-8"))


def _successor_argv(
    tmp_path: Path, archive: Path, crop_run: str, label: str, *, tag: str
) -> list[str]:
    model = tmp_path / "model.pt"
    model.write_bytes(MODEL_BYTES)
    out = tmp_path / "run" / "successor"
    return [
        "successor",
        *_member_argv(archive, crop_run, label),
        "--successor-run",
        _names(label)["successor"],
        "--keypoint-model-path",
        str(model),
        "--inspect-json",
        str(out / f"{tag}.inspect.json"),
        "--apply-json",
        str(out / f"{tag}.apply.json"),
        "--job-json",
        str(out / f"{tag}.job.json"),
        "--authority-visibility-attempts",
        "3",
        "--authority-visibility-delay-seconds",
        "0",
    ]


def _job_json(tmp_path: Path, tag: str) -> dict:
    return json.loads(
        (tmp_path / "run" / "successor" / f"{tag}.job.json").read_text(encoding="utf-8")
    )


def _root_attrs(archive: Path, *, consolidated: bool = False) -> dict:
    return dict(
        zarr.open_group(
            str(archive), mode="r", zarr_format=3, use_consolidated=consolidated
        ).attrs
    )


def test_successor_name_is_deterministic_from_the_raw_run() -> None:
    assert mod.keypoint_coordinate_successor_run_name("keypoints_plan_x") == (
        "keypoints_coordinate_successor_plan_x"
    )
    with pytest.raises(ValueError, match="planner's 'keypoints_' form"):
        mod.keypoint_coordinate_successor_run_name("raw_v2")
    with pytest.raises(ValueError, match="already a successor"):
        mod.keypoint_coordinate_successor_run_name(
            "keypoints_coordinate_successor_plan_x"
        )


def test_activation_job_plans_applies_and_reruns_as_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")

    status, job = _activate(tmp_path, archive, crop_run, "a", tag="first")

    assert status == 0, job
    assert job["status"] == "activated"
    assert job["activation_performed"] is True
    assert job["prior_authority"] is None
    assert job["replacement_decision"] == "no_prior_authority"
    assert job["consolidated_metadata_verified"] is True
    plan = json.loads(Path(job["plan_json"]).read_text(encoding="utf-8"))
    assert plan["payload"]["prior_authority_present"] is False
    attrs = _root_attrs(archive)
    assert attrs[KEYPOINT_BUNDLE_AUTHORITY_GENERATION_ATTR] == 1
    assert (
        attrs[KEYPOINT_BUNDLE_AUTHORITY_ATTR]["members"]["raw_keypoints"]["run_id"]
        == "keypoints_a"
    )
    assert _root_attrs(archive, consolidated=True)[KEYPOINT_BUNDLE_AUTHORITY_ATTR] == (
        attrs[KEYPOINT_BUNDLE_AUTHORITY_ATTR]
    )

    status, again = _activate(tmp_path, archive, crop_run, "a", tag="second")

    assert status == 0, again
    assert again["status"] == "already_active"
    assert again["activation_performed"] is False
    assert again["replacement_decision"] == "planned_bundle_already_active"
    assert again["prior_authority"] == job["authority_after"]
    assert _root_attrs(archive) == attrs


def test_activation_replaces_a_different_bundle_only_when_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="old", owner_seed="a")
    _publish_chain(tmp_path, monkeypatch, label="new", owner_seed="5", archive=archive)
    assert _activate(tmp_path, archive, crop_run, "old", tag="old")[0] == 0
    before = _root_attrs(archive)

    status, refused = _activate(tmp_path, archive, crop_run, "new", tag="unnamed")
    assert status == 1
    assert refused["status"] == "refused"
    assert "'keypoints_old' is active" in refused["error"]
    status, wrong = _activate(
        tmp_path, archive, crop_run, "new", tag="wrong", replace="keypoints_other"
    )
    assert status == 1 and wrong["status"] == "refused"
    assert _root_attrs(archive) == before

    status, replaced = _activate(
        tmp_path, archive, crop_run, "new", tag="named", replace="keypoints_old"
    )

    assert status == 0, replaced
    assert replaced["status"] == "activated"
    assert replaced["replacement_decision"] == "replace_named_active_bundle"
    assert replaced["prior_authority"]["raw_run"] == "keypoints_old"
    assert replaced["prior_authority"]["generation"] == 1
    assert replaced["authority_after"]["raw_run"] == "keypoints_new"
    assert _root_attrs(archive)[KEYPOINT_BUNDLE_AUTHORITY_GENERATION_ATTR] == 2
    # A successor bound to the replaced bundle could no longer be admitted.


def test_activation_refuses_replacement_flag_when_nothing_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")

    status, job = _activate(
        tmp_path, archive, crop_run, "a", tag="x", replace="keypoints_old"
    )

    assert status == 1
    assert "no keypoint bundle is active" in job["error"]
    assert KEYPOINT_BUNDLE_AUTHORITY_ATTR not in _root_attrs(archive)


def test_activation_refuses_a_crashed_lease_without_touching_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")
    lease = {
        "owner_uuid": "f" * 32,
        "plan_payload_digest": "0" * 64,
        "next_generation": 1,
        "policy": "dead_previous_attempt",
    }
    root = zarr.open_group(str(archive), mode="a", zarr_format=3, use_consolidated=False)
    root.attrs[KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR] = lease
    consolidate_metadata_capture_expected_warnings(archive)

    status, job = _activate(tmp_path, archive, crop_run, "a", tag="lease")

    assert status == 1
    assert job["status"] == "refused"
    assert "died after taking its lease" in job["error"]
    assert "Manual recovery" in job["error"]
    attrs = _root_attrs(archive)
    assert attrs[KEYPOINT_BUNDLE_AUTHORITY_LEASE_ATTR] == lease
    assert KEYPOINT_BUNDLE_AUTHORITY_ATTR not in attrs
    assert not (tmp_path / "run" / "activation" / "lease.plan.json").exists()


def test_successor_refuses_after_bounded_wait_when_no_authority_is_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")
    sleeps: list[float] = []
    args = mod.build_parser().parse_args(
        _successor_argv(tmp_path, archive, crop_run, "a", tag="none")
    )
    args.authority_visibility_delay_seconds = 2.5

    with pytest.raises(mod.KeypointAuthorityJobRefused, match="after 3 direct reads"):
        mod.run_successor(args, sleep_fn=sleeps.append)

    assert sleeps == [2.5, 2.5]
    assert not (archive / "keypoints_runs" / "keypoints_coordinate_successor_a").exists()


def test_successor_refuses_when_another_bundle_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")
    _publish_chain(tmp_path, monkeypatch, label="b", owner_seed="5", archive=archive)
    assert _activate(tmp_path, archive, crop_run, "b", tag="b")[0] == 0
    calls: list[str] = []
    monkeypatch.setattr(
        successor_cli,
        "inspect_keypoint_coordinate_successor_source",
        lambda **_kwargs: calls.append("inspect"),
    )

    status = mod.main(_successor_argv(tmp_path, archive, crop_run, "a", tag="other"))

    job = _job_json(tmp_path, "other")
    assert status == 1
    assert job["status"] == "refused"
    assert "raw member 'keypoints_b'" in job["error"]
    assert calls == []


def test_successor_runs_inspection_then_apply_against_the_active_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")
    assert _activate(tmp_path, archive, crop_run, "a", tag="a")[0] == 0
    calls: list[tuple[str, dict]] = []

    def inspect(**kwargs):  # noqa: ANN003, ANN202
        calls.append(("inspect", kwargs))
        return {"status": "ready"}

    def publish(**kwargs):  # noqa: ANN003, ANN202
        calls.append(("publish", kwargs))
        return {"status": "complete"}

    monkeypatch.setattr(
        successor_cli, "inspect_keypoint_coordinate_successor_source", inspect
    )
    monkeypatch.setattr(successor_cli, "publish_keypoint_coordinate_successor", publish)

    status = mod.main(_successor_argv(tmp_path, archive, crop_run, "a", tag="ok"))

    job = _job_json(tmp_path, "ok")
    assert status == 0, job
    assert job["status"] == "published"
    assert job["active_authority"]["raw_run"] == "keypoints_a"
    assert [name for name, _kwargs in calls] == ["inspect", "publish"]
    for _name, kwargs in calls:
        assert kwargs["source_run_id"] == "keypoints_a"
        assert kwargs["successor_run_id"] == "keypoints_coordinate_successor_a"
        assert kwargs["keypoint_model_path"] == tmp_path / "model.pt"
    inspected = json.loads(Path(job["inspect_json"]).read_text(encoding="utf-8"))
    assert inspected["mode"] == "dry_run"
    assert json.loads(Path(job["apply_json"]).read_text(encoding="utf-8"))[
        "status"
    ] == "complete"


def test_successor_real_inspection_refusal_stops_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unpatched successor inspection runs first and a refusal ends the job.

    This fixture's crop has no refined-detection source, so the production
    inspection refuses at the sealed-geometry crop binding; the apply step is
    never reached and the target run is never created.
    """

    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")
    assert _activate(tmp_path, archive, crop_run, "a", tag="a")[0] == 0
    applied: list[object] = []
    monkeypatch.setattr(
        successor_cli,
        "publish_keypoint_coordinate_successor",
        lambda **kwargs: applied.append(kwargs),
    )

    status = mod.main(_successor_argv(tmp_path, archive, crop_run, "a", tag="real"))

    job = _job_json(tmp_path, "real")
    assert status == 1
    assert "Successor inspection refused" in job["error"]
    inspected = json.loads(
        (tmp_path / "run" / "successor" / "real.inspect.json").read_text(
            encoding="utf-8"
        )
    )
    assert inspected["status"] == "failed"
    assert "refined_detect_runs" in inspected["error"]
    assert applied == []
    assert not (archive / "keypoints_runs" / "keypoints_coordinate_successor_a").exists()


def test_successor_refuses_and_keeps_a_partial_existing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")
    assert _activate(tmp_path, archive, crop_run, "a", tag="a")[0] == 0
    root = zarr.open_group(str(archive), mode="a", zarr_format=3, use_consolidated=False)
    partial = root["keypoints_runs"].create_group("keypoints_coordinate_successor_a")
    partial.attrs.update({"status": "failed", "palette_run_error": "earlier attempt"})
    calls: list[str] = []
    monkeypatch.setattr(
        successor_cli,
        "publish_keypoint_coordinate_successor",
        lambda **_kwargs: calls.append("publish"),
    )

    status = mod.main(_successor_argv(tmp_path, archive, crop_run, "a", tag="partial"))

    job = _job_json(tmp_path, "partial")
    assert status == 1
    assert "already exists but is not a complete coordinate successor" in job["error"]
    assert "deletes nothing" in job["error"]
    assert calls == []
    assert (archive / "keypoints_runs" / "keypoints_coordinate_successor_a").is_dir()


@pytest.mark.parametrize(
    ("source", "expected_status"),
    [("keypoints_runs/keypoints_a", 0), ("keypoints_runs/keypoints_other", 1)],
)
def test_successor_accepts_an_existing_complete_successor_of_the_planned_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, expected_status: int
) -> None:
    archive, crop_run = _publish_chain(tmp_path, monkeypatch, label="a", owner_seed="a")
    assert _activate(tmp_path, archive, crop_run, "a", tag="a")[0] == 0
    (archive / "keypoints_runs" / "keypoints_coordinate_successor_a").mkdir()
    admitted: list[str] = []

    def admission(analysis_zarr, *, run_path):  # noqa: ANN001, ANN202
        admitted.append(run_path)
        return SimpleNamespace(
            successor_authority={"payload": {"source": {"run_path": source}}},
            successor_authority_digest="1" * 64,
            active_keypoint_bundle_authority_digest="2" * 64,
            manifest_digest="3" * 64,
        )

    monkeypatch.setattr(
        "fisheye.shared.subject_position_keypoint_source."
        "load_keypoint_coordinate_successor_admission",
        admission,
    )
    monkeypatch.setattr(
        successor_cli,
        "publish_keypoint_coordinate_successor",
        lambda **_kwargs: pytest.fail("an existing successor must not be republished"),
    )

    status = mod.main(_successor_argv(tmp_path, archive, crop_run, "a", tag="exists"))

    job = _job_json(tmp_path, "exists")
    assert status == expected_status, job
    assert admitted == ["keypoints_runs/keypoints_coordinate_successor_a"]
    if expected_status == 0:
        assert job["status"] == "already_published"
    else:
        assert "successor of 'keypoints_runs/keypoints_other'" in job["error"]


def test_assignment_successor_check_retries_then_refuses(monkeypatch) -> None:
    attempts: list[str] = []
    sleeps: list[float] = []

    def admission(analysis_zarr, *, run_path):  # noqa: ANN001, ANN202
        attempts.append(run_path)
        if len(attempts) < 3:
            raise ValueError("stale view")
        return SimpleNamespace(
            successor_authority_digest="1" * 64,
            active_keypoint_bundle_authority_digest="2" * 64,
        )

    monkeypatch.setattr(
        "fisheye.shared.subject_position_keypoint_source."
        "load_keypoint_coordinate_successor_admission",
        admission,
    )
    result = mod.require_assignment_successor(
        Path("/x.zarr"), successor_run="s", attempts=3, delay_seconds=1.0,
        sleep_fn=sleeps.append,
    )
    assert result["run_path"] == "keypoints_runs/s"
    assert sleeps == [1.0, 1.0]

    attempts.clear()
    with pytest.raises(mod.KeypointAuthorityJobRefused, match="not admitted after 2"):
        mod.require_assignment_successor(
            Path("/x.zarr"), successor_run="s", attempts=2, delay_seconds=0,
            sleep_fn=sleeps.append,
        )


def test_recording_finalization_checks_the_successor_before_the_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    monkeypatch.setattr(
        recording_mod,
        "_require_assignment_successor",
        lambda analysis_zarr, *, successor_run: order.append(
            f"check:{successor_run}"
        )
        or {"run_path": f"keypoints_runs/{successor_run}"},
    )

    def pipeline_main(argv):  # noqa: ANN001, ANN202
        order.append("pipeline")
        assert argv[argv.index("--assignment-keypoint-group") + 1] == "keypoints_runs"
        assert argv[argv.index("--assignment-keypoints-run") + 1] == "succ"
        return 0

    monkeypatch.setattr(recording_mod.pipeline, "main", pipeline_main)
    argv = [
        "finalization",
        "--analysis-zarr",
        str(tmp_path / "a.zarr"),
        "--registry",
        str(tmp_path / "r.sqlite"),
        "--run-label",
        "label",
        "--pixel-crop-run",
        "crop",
        "--geometry-crop-run",
        "crop",
        "--assignment-keypoint-group",
        "keypoints_runs",
        "--assignment-keypoints-run",
        "succ",
    ]

    assert recording_mod.main(argv) == 0
    assert order == ["check:succ", "pipeline"]

    with pytest.raises(SystemExit):
        recording_mod.build_parser().parse_args(
            [*argv[:-3], "refined_keypoints_runs", "--assignment-keypoints-run", "x"]
        )
    with pytest.raises(ValueError, match="--assignment-keypoints-run"):
        recording_mod.main(argv[:-2])
