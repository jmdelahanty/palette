"""The maintained speed-peak recipe writes the same run, array for array.

Bout segmentation is gaining further recipes.  This pins what the maintained
``palette_speed_peak_event.v1`` writer stores for a fixed input, so adding a
recipe cannot change it unnoticed: every array's bytes, the recorded
parameters, the algorithm contract and the exact array manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from fisheye.analysis import detect_bouts_multi_level as mod
from fisheye.analysis._exact_tabular_run_schema import collect_run_arrays
from tests.unit.fisheye.test_detect_bouts_multi_level import (
    _make_track_kinematics_archive,
)

# Values written by main dfc109da6 (2026-12-23), before any other recipe existed.
PINNED = {
    "arrays_sha256": "1174d9a0cff5ff05888fd87f2c953d862d815916258a5eed3d4dbe110764fe8d",
    "array_count": 132,
    "parameters_sha256": "63b5a92ca0db79c0c237d728de39b2e634dfd857ecad0c6ccb4e41bf7279de80",
    "algorithm_contract_sha256": "48999683ecdb6b4e988eaa6769631c402c8f56b2e14281791939757f8ff09d08",
    "array_manifest_payload_digest": "4664d1f9d01a843569406bb97e73571395ebac3a4229949c566493826b4f8b0f",
    "attribute_names_sha256": "a94038fe3e04df5509d726a601c685693a33841cc672b8f0b4c71ad3db03b99b",
}


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def speed_recipe_run_facts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    zarr_path = _make_track_kinematics_archive(tmp_path, monkeypatch)
    assert (
        mod.main(
            [
                str(zarr_path),
                "--run-name",
                "bouts",
                "--track-kinematics-run",
                "tk_1",
                *mod.swim_bout_recipe_arguments(),
            ]
        )
        == 0
    )
    run = zarr.open_group(str(zarr_path), mode="r")["analysis/swim_bout_runs/bouts"]
    attrs = json.loads(json.dumps(dict(run.attrs)))
    arrays = collect_run_arrays(run)
    digest = hashlib.sha256()
    for path in sorted(arrays):
        values = np.asarray(arrays[path][...])
        digest.update(path.encode())
        digest.update(values.dtype.str.encode())
        digest.update(repr(tuple(values.shape)).encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    return {
        "arrays_sha256": digest.hexdigest(),
        "array_count": len(arrays),
        "parameters_sha256": _sha256_json(attrs["parameters"]),
        "algorithm_contract_sha256": attrs["swim_bout_algorithm_contract_sha256"],
        "array_manifest_payload_digest": attrs["array_schema_manifest"]["payload_digest"],
        "attribute_names_sha256": _sha256_json(sorted(attrs)),
    }


def test_speed_peak_recipe_run_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert speed_recipe_run_facts(tmp_path, monkeypatch) == PINNED


def test_the_pinned_facts_do_not_depend_on_where_the_recording_lives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = speed_recipe_run_facts(tmp_path / "a", monkeypatch)
    second = speed_recipe_run_facts(tmp_path / "another" / "place", monkeypatch)
    assert first == second
