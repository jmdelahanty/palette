"""One mandatory preflight for the explicit native experimental input profile."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .appearance import validate_appearance_witness
from .chaser_role_v7 import validate_chaser_count_cap, validate_chaser_runtime
from .citrus_subject_snapshot import SNAPSHOT_PATH as SUBJECT_SNAPSHOT_PATH
from .citrus_subject_snapshot import check_receipt_subject_reference
from .common import PROFILE, canonical_json, digest, require
from .correspondence import (
    BINDING,
    validate_capacity_preflight,
    validate_component_correspondence,
)
from .declared_orientation import validate_declared_orientation
from .geometry import validate_geometry
from .identity import validate_recording_identity
from .imaging_configuration import validate_calibration_imaging
from .integrity import (
    refuse_offline_seal,
    source_identity,
    validate_external_receipt,
    validate_internal_integrity,
)
from .phototaxis import validate_phototaxis_states
from .pose import COMPONENT as POSE_COMPONENT
from .pose import require_pose_version_for_binding
from .protocol import validate_protocol
from .rig_provenance import validate_rig_provenance
from .rows import validate_table_relations
from .subject_declaration import validate_subject_declaration
from .schema import APPEARANCE, read_json
from .video_overlay import STATES as VIDEO_OVERLAY_STATES
from .video_overlay import validate_video_overlay_states

TABLE_COMPONENTS = {
    "frames": "/frames/stimulus",
    "chaser": "/components/chaser/states",
    "visual_appearance": APPEARANCE,
    "independent_motion_grid": "/components/independent_motion_grid/states",
    "moving_grating": "/components/moving_grating/states",
    "phototaxis": "/components/phototaxis/states",
    "video_tracking_overlay": VIDEO_OVERLAY_STATES,
    "bounding_boxes": "/observations/bounding_boxes",
    "events": "/events/records",
    "runtime_trials": "/trials/trial_index",
    "region_routing": "/observations/region_routing",
    "region_candidates": "/observations/region_candidates",
    "display_submissions": "/timing/display_submissions/frame_submissions",
}


@dataclass(frozen=True)
class UnifiedH5Admission:
    profile: str
    source_identity: dict
    source_sha256: str
    finalization_receipt: dict
    dependency_count: int
    internal_manifest_sha256: str
    frame_count: int
    component_rows: dict[str, int]
    geometry_scope: str
    recording_id: str
    camera_serial: str
    protocol_semantic_sha256: str
    protocol_execution_sha256: str
    node_kinds: dict[str, str]
    # The admitted catalog binding, and the stimulus angle convention it fixes
    # (``canvas_y_down_clockwise_legacy`` or ``atan2_negative_y_x_degrees``).
    # Readers of stimulus angles use this, never the file's date or attributes.
    catalog: str
    stimulus_angle_convention: str
    selector_eligible: bool = False
    # Producer defects read under a recorded rule (phototaxis states), and
    # reactive step-first rows whose freshness the file cannot show. Present
    # in the claims only when non-empty, so earlier admissions are unchanged.
    producer_defects: dict = field(default_factory=dict)
    unverified_phototaxis_step_starts: int = 0
    # Calibration imaging v1 (agent-contracts #150/#151): sorted, distinct
    # codes for values admitted but flagged (placement_check / dish instance
    # check not done), and admission revision 8's
    # protocol_chaser_count_semantic_differs under older bindings
    # (agent-contracts #155). In the claims only when non-empty, like the two
    # above, so the claims of every recording admitted before are unchanged.
    admission_flags: tuple[str, ...] = ()

    def manifest_claims(self):
        return {
            "profile": self.profile,
            "source_sha256": self.source_sha256,
            "finalization_receipt_sha256": digest(
                canonical_json(self.finalization_receipt)
            ),
            "dependency_count": self.dependency_count,
            "internal_manifest_sha256": self.internal_manifest_sha256,
            "frame_count": self.frame_count,
            "component_rows": self.component_rows,
            "geometry_scope": self.geometry_scope,
            "recording_id": self.recording_id,
            "camera_serial": self.camera_serial,
            "protocol_semantic_sha256": self.protocol_semantic_sha256,
            "protocol_execution_sha256": self.protocol_execution_sha256,
            "catalog": self.catalog,
            "stimulus_angle_convention": self.stimulus_angle_convention,
            "selector_eligible": False,
            **({"producer_defects": self.producer_defects} if self.producer_defects else {}),
            **(
                {"unverified_phototaxis_step_starts": self.unverified_phototaxis_step_starts}
                if self.unverified_phototaxis_step_starts
                else {}
            ),
            **({"admission_flags": list(self.admission_flags)} if self.admission_flags else {}),
        }


def _accounting(h5, integrity, correspondence):
    outcomes = {value["component_id"]: value for value in integrity.component_outcomes}
    counts = {
        name: h5[path].shape[0] for name, path in TABLE_COMPONENTS.items() if path in h5
    }
    counts.update(
        # The correspondence receipt's scope is canonical frames and chaser;
        # grid/grating rows are validated as frame-source joins, not counted here.
        correspondence=correspondence.mapped_frame_count
        + correspondence.component_rows.get("chaser", 0),
        geometry=1,
        recording_association=1,
    )
    if integrity.pose_rows is not None:
        counts[POSE_COMPONENT] = integrity.pose_rows
    for name, count in counts.items():
        value = outcomes.get(name)
        require(
            value is not None
            and value["requirement"] == "required"
            and value["status"] == "complete"
            and value["expected_rows"] == value["written_rows"] == count,
            f"component_accounting_mismatch:{name}",
        )
    for name, value in outcomes.items():
        if name not in counts:
            require(
                name in TABLE_COMPONENTS
                and value["requirement"] == "not_applicable"
                and value["expected_rows"] == value["written_rows"] == 0,
                f"unresolved_component_accounting:{name}",
            )
    return counts


def validate_artifact(
    h5, *, source_h5: Path, finalization_receipt: dict
) -> UnifiedH5Admission:
    refuse_offline_seal(h5)
    identity = validate_external_receipt(
        h5, source_h5=source_h5, receipt=finalization_receipt
    )
    integrity = validate_internal_integrity(h5)
    # After the integrity gate: the sidecar bytes it compares against are sealed.
    validate_rig_provenance(h5)
    # Subject declaration v2 (agent-contracts #126): its bytes are bound by
    # the integrity gate; its checksum attrs and the snapshot pairing here.
    validate_subject_declaration(h5)
    binding = validate_capacity_preflight(h5)
    # Revision 8's chaser count cap, before the protocol contract so a v7
    # file names the count rather than a trial index schema refusal. Under
    # older bindings it returns semantic_differs as a flag (agent-contracts #155).
    chaser_flags = validate_chaser_count_cap(h5, binding)
    validate_table_relations(h5, integrity.table_descriptors)
    correspondence = validate_component_correspondence(h5)
    snapshot, execution = validate_protocol(
        h5, binding["stimulus_angle_convention"], binding["admits_heading_split"]
    )
    # Revision 8: the runtime chaser-role rules (semantic v7), and no
    # chaser_role before v7.
    validate_chaser_runtime(h5, snapshot.semantic_payload.get("normalization_policy"))
    phototaxis = {}
    validate_phototaxis_states(
        h5, snapshot, execution, camera_serial=correspondence.camera_serial, report=phototaxis
    )
    geometry = validate_geometry(
        h5, read_json(h5, BINDING, canonical=True), integrity.table_descriptors
    )
    # Recipes v5/v6's per-arena z_eff in its formula case, and Citrus's imaging
    # configuration record (calibration imaging v1; after geometry: both read
    # arena_config_json).
    admission_flags = validate_calibration_imaging(
        h5, snapshot.semantic_payload.get("normalization_policy")
    )
    # Citrus's declared-orientation check (agent-contracts #135; after
    # geometry: it reads the active homography and the arena region).
    validate_declared_orientation(h5)
    # Revision 7: pose v3 under video_overlay_v1, and the overlay states only
    # under a binding that admits them (after geometry: they read its
    # homography and arena origin).
    require_pose_version_for_binding(h5, binding)
    outcomes = {value["component_id"]: value for value in integrity.component_outcomes}
    overlay = validate_video_overlay_states(
        h5, binding, camera_serial=correspondence.camera_serial, outcomes=outcomes
    )
    validate_recording_identity(h5, finalization_receipt, geometry, snapshot)
    check_receipt_subject_reference(
        read_json(h5, SUBJECT_SNAPSHOT_PATH) if SUBJECT_SNAPSHOT_PATH in h5 else None,
        finalization_receipt,
    )
    authored = read_json(h5, "/protocol/authored/protocol_trial_index_json")
    declared = any(
        chaser.get("appearance") is not None
        for step in authored["steps"]
        for chaser in step.get("features", {}).get("chasers", [])
    )
    require(not declared or APPEARANCE in h5, "declared_appearance_missing")
    if APPEARANCE in h5:
        validate_appearance_witness(h5)
    counts = _accounting(h5, integrity, correspondence)
    require(
        source_identity(h5, Path(source_h5)) == identity, "source_h5_generation_changed"
    )
    return UnifiedH5Admission(
        profile=PROFILE,
        source_identity=identity,
        source_sha256=finalization_receipt["contract"]["h5_artifact"]["sha256"],
        finalization_receipt=finalization_receipt,
        dependency_count=integrity.dependency_count,
        internal_manifest_sha256=integrity.manifest_sha256,
        frame_count=counts["frames"],
        component_rows=counts,
        geometry_scope=geometry["scope"],
        recording_id=correspondence.recording_id,
        camera_serial=correspondence.camera_serial,
        protocol_semantic_sha256=snapshot.semantic_hash,
        protocol_execution_sha256=execution.execution_hash,
        node_kinds=dict(integrity.nodes),
        catalog=binding["catalog"],
        stimulus_angle_convention=binding["stimulus_angle_convention"],
        producer_defects={
            **phototaxis.get("producer_defects", {}),
            **overlay.get("producer_defects", {}),
        },
        unverified_phototaxis_step_starts=phototaxis.get("unverified_step_start_rows", 0),
        admission_flags=tuple(sorted({*admission_flags, *chaser_flags})),
    )
