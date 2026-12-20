from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import pytest

from fisheye.diagnostics.zarr_storage_census import (
    DETECTION_OUTPUT,
    DETECTION_SUMMARY_OUTPUT,
    SCHEMA_OUTPUT,
    SUMMARY_OUTPUT,
    WRITER_OUTPUT,
    build_census,
    main,
    render_artifacts,
    render_detection_inventory,
    render_summary,
    summarize_census,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def _build() -> dict[str, object]:
    return build_census(REPO_ROOT)


def test_array_spec_census_matches_current_repository_baseline() -> None:
    census = _build()
    schema = census["schema_document"]
    summary = summarize_census(schema, census["writer_document"])

    assert summary["array_spec_declaration_count"] == 450
    assert summary["array_spec_unique_leaf_name_count"] == 270
    assert summary["array_spec_unique_signature_count"] == 343
    assert summary["array_spec_ambiguous_leaf_name_count"] == 43

    ambiguous = {row["array_name"]: row for row in schema["array_spec_ambiguities"]}
    assert "frame_indices" in ambiguous
    assert "masks_roi" in ambiguous
    assert all(row["review_status"] == "unresolved" for row in ambiguous.values())


def test_stage_bound_and_unbound_array_specs_remain_distinct() -> None:
    occurrences = _build()["schema_document"]["occurrences"]

    keypoints_img = next(
        row
        for row in occurrences
        if row["source_kind"] == "array_spec_stage_binding"
        and row["path_pattern"] == "keypoints_runs/<run>/keypoints_img"
    )
    assert keypoints_img["dtype"] == "float64"
    assert keypoints_img["shape_template"] == ["n_rois", "n_keypoints", 2]
    assert keypoints_img["contract_mapping_status"] == "exact"
    assert keypoints_img["canonical_contract_id"] == "palette.array.keypoints_img"

    standalone_analysis = [
        row
        for row in occurrences
        if row["source_kind"] == "array_spec_unbound_declaration"
        and row["file"].endswith("analysis_stage_arrays.py")
    ]
    assert standalone_analysis
    assert all(
        str(row["path_pattern"]).startswith("<declaration:")
        for row in standalone_analysis
    )

    legacy_eye = next(
        row
        for row in occurrences
        if row["source_kind"] == "array_spec_stage_binding"
        and row["path_pattern"] == "eye_masks_runs/<run>/masks_roi"
    )
    assert legacy_eye["status"] == "legacy_only"
    assert legacy_eye["contract_mapping_status"] == "candidate"


def test_training_required_array_declarations_are_schema_evidence() -> None:
    schema = _build()["schema_document"]
    declarations = [
        row
        for row in schema["occurrences"]
        if row["source_kind"] == "reader_required_array_declaration"
        and row["file"].endswith("export_subject_mask_training_zarr.py")
    ]
    assert declarations
    paths = {row["path_pattern"] for row in declarations}
    assert "crop_runs/<run>/roi_images" in paths
    assert "subject_mask_runs/<run>/masks_roi" in paths
    assert "source_index/source_dataset_idx" in paths
    assert all(row["required"] is True for row in declarations)


def test_writer_census_covers_direct_wrapped_training_and_manual_writers() -> None:
    writer_document = _build()["writer_document"]
    sites = writer_document["sites"]
    summary = summarize_census(_build()["schema_document"], writer_document)

    assert summary["direct_zarr_api_site_count"] > 0
    assert summary["writer_wrapper_call_site_count"] > 0
    assert summary["manual_zarr_metadata_site_count"] == 1

    assert any(
        row["file"].endswith("export_keypoint_training_zarr.py")
        and row["api_method"] == "require_array"
        and row["surface_class"] == "training"
        for row in sites
    )
    assert any(
        row["file"].endswith("export_acquisition_crop_pose_training_zarr.py")
        and row["call_kind"] == "writer_wrapper_call"
        and row["array_name"] == "keypoints_img"
        and row["dtype"] == "float64"
        for row in sites
    )
    manual = next(row for row in sites if row["call_kind"] == "manual_zarr_metadata")
    assert manual["array_name"] == "encoded_global_masks_roi"
    assert manual["zarr_format_expression"] == "3"
    assert manual["compressors_expression"] == "bytes + zstd(level=0, checksum=False)"


def test_writer_census_covers_derived_caches_and_publication_copy() -> None:
    sites = _build()["writer_document"]["sites"]

    mask_store_names = {
        row["array_name"]
        for row in sites
        if row["file"].endswith("shared/mask_store.py")
    }
    assert {"masks_packed", "counts", "indptr", "present"} <= mask_store_names

    contour_names = {
        row["array_name"]
        for row in sites
        if row["file"].endswith("refined_subject_component_contours.py")
    }
    assert {"ptr", "len", "points_xy"} <= contour_names

    assert any(
        row["writer_symbol"]
        == "fisheye.shared.zarr_sharded_copy:copy_completed_run_to_sharded"
        for row in sites
    )


def test_writer_records_retain_physical_and_classification_fields() -> None:
    sites = _build()["writer_document"]["sites"]
    required_fields = {
        "site_id",
        "file",
        "ordinal",
        "enclosing_symbol",
        "call_kind",
        "path_pattern",
        "declaring_stage",
        "declaring_stage_basis",
        "array_name_expression",
        "dtype_expression",
        "shape_expression",
        "chunks_expression",
        "shards_expression",
        "compressor_expression",
        "compressors_expression",
        "filters_expression",
        "serializer_expression",
        "zarr_format_expression",
        "surface_class",
        "status",
        "access_pattern",
        "write_lifecycle",
        "consumer",
        "contract_mapping_status",
    }
    assert sites
    assert all(required_fields <= set(row) for row in sites)
    assert len({row["site_id"] for row in sites}) == len(sites)


def test_generated_artifacts_are_deterministic() -> None:
    # Use the real repository as input, but direct generated output to a copied
    # root is not supported because source-relative paths are part of the scan.
    # Determinism is therefore checked in memory and serialization is exercised
    # against the checked-in root in the separate --check invariant.
    first = _build()
    second = build_census(REPO_ROOT)
    assert first == second
    assert "What `ArraySpec` Represents Today" in render_summary(first)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_checked_in_census_artifacts_match_generator() -> None:
    census = _build()
    expected = {
        SCHEMA_OUTPUT: json.dumps(census["schema_document"], indent=2, sort_keys=True)
        + "\n",
        WRITER_OUTPUT: json.dumps(census["writer_document"], indent=2, sort_keys=True)
        + "\n",
        DETECTION_OUTPUT: json.dumps(
            census["detection_document"], indent=2, sort_keys=True
        )
        + "\n",
        SUMMARY_OUTPUT: render_summary(census),
        DETECTION_SUMMARY_OUTPUT: render_detection_inventory(
            census["detection_document"]
        ),
    }
    for relative, content in expected.items():
        assert (REPO_ROOT / relative).read_text(encoding="utf-8") == content


def _walk_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        keys = set(value)
        for item in value.values():
            keys |= _walk_keys(item)
        return keys
    if isinstance(value, list):
        return set().union(*(_walk_keys(item) for item in value)) if value else set()
    return set()


def test_record_ids_are_unique_and_line_free_across_real_repository() -> None:
    census = _build()
    schema = census["schema_document"]
    writer = census["writer_document"]
    detection = census["detection_document"]
    occurrence_ids = [row["occurrence_id"] for row in schema["occurrences"]]
    site_ids = [row["site_id"] for row in writer["sites"]]
    assert len(set(occurrence_ids)) == len(occurrence_ids)
    assert len(set(site_ids)) == len(site_ids)
    assert not set(occurrence_ids) & set(site_ids)
    # Every id resolves to a current line through the opt-in index only.
    line_index = census["line_index"]
    assert set(line_index) == set(occurrence_ids) | set(site_ids)
    assert all(isinstance(entry["line"], int) for entry in line_index.values())
    for document in (schema, writer, detection):
        assert document["schema_version"] >= 2
        assert "line" not in _walk_keys(document)
    assert "function_definition_count" not in writer["wrapper_analysis"]
    assert "writer_function_count" not in writer["wrapper_analysis"]


# --- merge stability against a small synthetic source tree -------------------

_STAGE_ARRAYS = """\
DETECT_SPEC = StageSpec(
    "detect",
    "detect_runs/<run>/",
    (ArraySpec("frame_indices", "int32", ("n_detections",), True, "rows"),),
)
DETECT_QUALITY_SPEC = StageSpec(
    "detect_quality",
    "detect_runs/<run>/quality_reports/<qrun>/",
    (ArraySpec("quality_flags", "int8", ("n_frames",), True, "flags"),),
)
REFINED_DETECT_SPEC = StageSpec(
    "refined_detect",
    "refined_detect_runs/<run>/",
    (),
    {
        "instances": (
            ArraySpec("instance_key", "uint64", ("n_instances",), True, "key"),
        ),
        "source_detections": (
            ArraySpec("frame_indices", "int32", ("n_source",), True, "rows"),
        ),
    },
)
"""

_ANALYSIS_ARRAYS = """\
SPEED_ARRAYS = (
    ArraySpec("speed", "float32", ("n_frames",), True, "speed"),
)
"""

_WRITER = """\
import zarr

REQUIRED_OUTPUT_ARRAYS = ("alpha", "beta")


def unrelated(value):
    return value + 1


def write_outputs(group, values):
    group.create_array("alpha", data=values.astype("float32"), chunks=(16,))
    group.create_array("beta", shape=(4,), dtype="int32")


def write_twice(group, values):
    group.create_array("gamma", shape=(4,), dtype="uint8")
    group.create_array("gamma", shape=(4,), dtype="uint8")
"""


def _synthetic_tree(root: Path, writer_source: str = _WRITER) -> Path:
    zarr_pkg = root / "src" / "fisheye" / "shared" / "zarr"
    zarr_pkg.mkdir(parents=True)
    (zarr_pkg / "stage_arrays.py").write_text(_STAGE_ARRAYS, encoding="utf-8")
    (zarr_pkg / "analysis_stage_arrays.py").write_text(
        _ANALYSIS_ARRAYS, encoding="utf-8"
    )
    (root / "src" / "fisheye" / "writer.py").write_text(writer_source, encoding="utf-8")
    (root / "scripts").mkdir()
    return root


def _artifacts(root: Path) -> dict[Path, str]:
    return render_artifacts(build_census(root))


def _sites(root: Path) -> dict[str, dict[str, object]]:
    sites = build_census(root)["writer_document"]["sites"]
    return {str(row["site_id"]): row for row in sites}


def test_blank_lines_comments_and_other_functions_leave_artifacts_identical(
    tmp_path: Path,
) -> None:
    root = _synthetic_tree(tmp_path)
    before = _artifacts(root)
    shifted = "# a comment pushes every line down\n\n\n" + _WRITER.replace(
        "def unrelated(value):\n    return value + 1\n",
        "def unrelated(value):\n    # edited\n\n    total = value + 1\n"
        "    return total\n\n\ndef added_helper():\n    return None\n",
    ).replace(
        "def write_outputs(group, values):\n",
        "def write_outputs(group, values):\n    # explain the writer\n\n",
    )
    (root / "src" / "fisheye" / "writer.py").write_text(shifted, encoding="utf-8")
    (root / "src" / "fisheye" / "shared" / "zarr" / "stage_arrays.py").write_text(
        "# header\n\n" + _STAGE_ARRAYS, encoding="utf-8"
    )
    after = build_census(root)
    assert render_artifacts(after) == before
    # The opt-in line index still reports the moved lines.
    alpha = next(
        row for row in after["writer_document"]["sites"] if row["array_name"] == "alpha"
    )
    line = after["line_index"][alpha["site_id"]]["line"]
    assert (
        shifted.splitlines()[line - 1].strip().startswith('group.create_array("alpha"')
    )


def test_unrelated_modules_leave_artifacts_identical(tmp_path: Path) -> None:
    root = _synthetic_tree(tmp_path)
    before = _artifacts(root)
    (root / "src" / "fisheye" / "registry_helper.py").write_text(
        "def lookup(key):\n    return key\n", encoding="utf-8"
    )
    # Matches the textual writer prefilter but is h5py, not Zarr: parsed, no record.
    (root / "scripts" / "legacy_h5.py").write_text(
        "import h5py\n\n\ndef save(f, x):\n    f.create_dataset('x', data=x)\n",
        encoding="utf-8",
    )
    assert _artifacts(root) == before


def test_added_writer_site_changes_only_its_own_records(tmp_path: Path) -> None:
    root = _synthetic_tree(tmp_path)
    before = _sites(root)
    before_text = _artifacts(root)
    (root / "docs" / "diagnostics").mkdir(parents=True)
    assert main(["--repo-root", str(root), "--write"]) == 0
    (root / "src" / "fisheye" / "writer.py").write_text(
        _WRITER.replace(
            "def write_outputs(group, values):\n",
            "def write_outputs(group, values):\n"
            '    group.create_array("delta", shape=(2,), dtype="float64")\n',
        ),
        encoding="utf-8",
    )
    after = _sites(root)
    added = set(after) - set(before)
    assert set(before) <= set(after)
    assert len(added) == 1
    assert after[added.pop()]["array_name"] == "delta"
    assert all(after[site_id] == row for site_id, row in before.items())
    # A real new writer site still fails the gate until regenerated.
    with pytest.raises(SystemExit, match="stale Zarr census artifacts"):
        main(["--repo-root", str(root), "--check"])
    assert main(["--repo-root", str(root), "--write"]) == 0
    assert main(["--repo-root", str(root), "--check"]) == 0
    assert _artifacts(root) != before_text


def test_identical_writer_calls_get_distinct_stable_ids(tmp_path: Path) -> None:
    root = _synthetic_tree(tmp_path)
    gamma = sorted(
        (row["ordinal"], site_id)
        for site_id, row in _sites(root).items()
        if row["array_name"] == "gamma"
    )
    assert [ordinal for ordinal, _ in gamma] == [0, 1]
    assert gamma[0][1] != gamma[1][1]
    (root / "src" / "fisheye" / "writer.py").write_text(
        _WRITER.replace(
            "def write_twice(group, values):\n",
            "def write_twice(group, values):\n"
            "    # spacing\n\n"
            '    group.create_array("other", shape=(1,), dtype="uint8")\n',
        ),
        encoding="utf-8",
    )
    again = sorted(
        (row["ordinal"], site_id)
        for site_id, row in _sites(root).items()
        if row["array_name"] == "gamma"
    )
    assert again == gamma


def test_with_lines_writes_only_the_requested_path(tmp_path: Path) -> None:
    root = _synthetic_tree(tmp_path / "repo")
    out = tmp_path / "lines.json"
    assert main(["--repo-root", str(root), "--with-lines", str(out)]) == 0
    assert not (root / "docs").exists()
    index = json.loads(out.read_text(encoding="utf-8"))
    census = build_census(root)
    assert index == census["line_index"]
    source = (root / "src" / "fisheye" / "writer.py").read_text().splitlines()
    for site in census["writer_document"]["sites"]:
        entry = index[site["site_id"]]
        assert entry["file"] == site["file"]
        assert "create_array" in source[entry["line"] - 1]


def test_persisted_json_has_no_aggregate_counts_and_markdown_matches_records() -> None:
    census = _build()
    schema = json.loads((REPO_ROOT / SCHEMA_OUTPUT).read_text(encoding="utf-8"))
    writer = json.loads((REPO_ROOT / WRITER_OUTPUT).read_text(encoding="utf-8"))
    detection = json.loads((REPO_ROOT / DETECTION_OUTPUT).read_text(encoding="utf-8"))
    for document in (schema, writer, detection):
        assert "summary" not in document
    for document in (schema, writer):
        assert not any(key.endswith("_count") for key in document["coverage"])
    assert set(writer["wrapper_analysis"]) == {"writer_functions"}

    # Recount independently from the persisted records, then find each number in
    # the generated Markdown, which must not depend on any persisted count.
    occurrences = schema["occurrences"]
    sites = writer["sites"]
    declared = [
        row
        for row in occurrences
        if row["source_kind"]
        in {"array_spec_stage_binding", "array_spec_unbound_declaration"}
    ]
    declared_names = {row["array_name"] for row in declared if row["array_name"]}
    writer_names = {row["array_name"] for row in sites if row["array_name"]}
    kinds = [row["call_kind"] for row in sites]
    markdown = (REPO_ROOT / SUMMARY_OUTPUT).read_text(encoding="utf-8")
    assert markdown == render_summary(census)
    expected_lines = [
        f"- `{len(declared)}` `ArraySpec` occurrences, `{len(declared_names)}` leaf names",
        f"- `{len(schema['array_spec_ambiguities'])}` `ArraySpec` leaf names with multiple signatures;",
        f"- `{sum(row['source_kind'] == 'reader_required_array_declaration' for row in occurrences)}` additional reader/validator",
        f"- `{len(sites)}` writer sites: `{kinds.count('direct_zarr_api')}` direct APIs, "
        f"`{kinds.count('writer_wrapper_call')}` resolved wrapper calls, and "
        f"`{kinds.count('manual_zarr_metadata')}` manual metadata-created arrays;",
        f"- `{sum(not row['array_name'] for row in sites)}` writer sites retain a dynamic",
        f"- `{len(writer_names - declared_names)}` writer-observed leaf names have no `ArraySpec`",
        f"- Declared leaf names: `{len(declared_names)}`",
        f"- Writer-observed leaf names: `{len(writer_names)}`",
        f"- Names present in both views: `{len(declared_names & writer_names)}`",
        f"- Declared names without a statically resolved writer name: `{len(declared_names - writer_names)}`",
    ]
    for expected in expected_lines:
        assert any(
            line.startswith(expected) for line in markdown.splitlines()
        ), expected
    surfaces: dict[str, int] = {}
    for row in sites:
        surfaces[row["surface_class"]] = surfaces.get(row["surface_class"], 0) + 1
    for surface, count in surfaces.items():
        assert f"| {surface} | {count} |" in markdown
