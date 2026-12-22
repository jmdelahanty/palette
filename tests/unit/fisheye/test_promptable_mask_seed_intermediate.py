"""The infer script's intermediate, Palette's reader for it, and its chain probe."""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys

import numpy as np
import pytest
import zarr

from fisheye.flow import probes
from fisheye.segmentation import promptable_mask_seed_intermediate as pmi
from tests.unit.fisheye import _promptable_seed_fixtures as fx


@pytest.fixture()
def store(tmp_path):
    return fx.make_store(tmp_path / "rec_training.zarr")


@pytest.fixture()
def intermediate(store, tmp_path):
    path = tmp_path / "jobs" / "seed.npz"
    path.parent.mkdir()
    fx.write_intermediate(store, path)
    return path


def _probe_values(store, path, crop_run=fx.CROP_RUN):
    return {"training_zarr": str(store), "crop_run": crop_run, "seed_intermediate": str(path)}


# --- the script ---------------------------------------------------------------


def test_the_script_imports_no_palette_code_and_loads_the_model_libraries_lazily():
    tree = ast.parse(fx.INFER_SCRIPT.read_text(encoding="utf-8"))
    top_level, everywhere = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            everywhere.update(name.split(".")[0] for name in names)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            top_level.update(name.split(".")[0] for name in names)
    assert "fisheye" not in everywhere and "tests" not in everywhere
    assert not top_level & {"torch", "sam3", "PIL", "zarr"}
    assert top_level <= {"__future__", "argparse", "datetime", "hashlib", "io", "json", "os",
                         "pathlib", "platform", "sys", "typing", "uuid", "numpy"}


def test_the_script_runs_isolated_from_palettes_source(tmp_path):
    # -I: no PYTHONPATH, no user site, and the script's folder is not on sys.path.
    completed = subprocess.run(
        [sys.executable, "-I", str(fx.INFER_SCRIPT), "--help"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--finetuned-state-sha256" in completed.stdout


def test_format_constants_are_identical_in_the_script_and_in_palette():
    script = fx.load_infer_script()
    for name in ("INTERMEDIATE_SCHEMA", "HEADER_KEY", "SIGNATURE_KEY", "PROMPT_RECIPES",
                 "SCORE_RULE", "ARRAY_SUFFIXES"):
        assert getattr(script, name) == getattr(pmi, name), name
    arrays = {"b": np.arange(6, dtype=np.int32).reshape(2, 3), "a": np.zeros((0, 4), np.float16),
              pmi.HEADER_KEY: np.zeros(3, np.uint8)}
    assert script.payload_sha256(arrays) == pmi.payload_sha256(arrays)


def test_the_script_writes_an_intermediate_palette_reads(store, intermediate):
    read = pmi.read_seed_intermediate(intermediate)
    assert read.row_count == 5 and read.roi_shape == (fx.SIZE, fx.SIZE)
    assert read.file_sha256 == hashlib.sha256(intermediate.read_bytes()).hexdigest()
    crop = zarr.open_group(str(store), mode="r", use_consolidated=False)["crop_runs"][fx.CROP_RUN]
    assert np.array_equal(read.source_row_signature, crop["source_row_signature"][:])
    fish = read.detections["fish"]
    # Row 0's 0.3 fish is below the threshold; row 3 keeps both of its fish.
    assert fish.rows.tolist() == [0, 1, 2, 3, 3, 4]
    assert np.all(fish.scores > fx.THRESHOLD)
    eyes = read.detections["eye"]
    assert eyes.rows.tolist() == [0, 0, 1, 1, 2, 3, 3, 3, 4, 4]
    # Sorted by descending score within a row: row 0's lower eye (0.8) first.
    assert np.array_equal(eyes.mask(0, fx.SIZE), fx.disk(fx.EYE_LOWER_XY, 3))
    bladder = read.detections["swim_bladder"]
    assert bladder.empty_dropped.tolist() == [1, 0, 0, 0, 0]
    assert read.header["model"]["finetuned_state_sha256"] == fx.WEIGHTS_SHA
    assert read.header["prompt_recipe_id"] == fx.RECIPE


def test_the_script_refuses_an_existing_destination_and_leaves_no_temporary_file(store, intermediate):
    before = intermediate.read_bytes()
    script = fx.load_infer_script()
    with pytest.raises(script.Refused, match="destination exists"):
        fx.write_intermediate(store, intermediate)
    assert intermediate.read_bytes() == before
    assert [p.name for p in intermediate.parent.iterdir()] == [intermediate.name]


def test_the_script_refuses_unknown_recipes_bad_crop_runs_and_wrong_digests(store, tmp_path):
    script = fx.load_infer_script()
    with pytest.raises(script.Refused, match="crop run is absent"):
        fx.write_intermediate(store, tmp_path / "x.npz", rows_crop_run="nope")
    with pytest.raises(script.Refused, match="recipe"):
        script.collect_detections(np.zeros((1, 4, 4), np.uint8), fx.FakePredictor({}),
                                  recipe_id="v0", score_threshold=0.5)
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    assert script.verify_file_digest(weights, good, label="w") == good
    with pytest.raises(script.Refused, match="sealed"):
        script.verify_file_digest(weights, "0" * 64, label="w")
    assert script.main([
        "--store", str(store), "--crop-run", fx.CROP_RUN, "--base-weights", str(weights),
        "--base-weights-sha256", "0" * 64, "--finetuned-state", str(weights),
        "--finetuned-state-sha256", good, "--score-threshold", "0.5",
        "--prompt-recipe-id", fx.RECIPE, "--output", str(tmp_path / "y.npz"),
    ]) == script.EXIT_REFUSED
    assert not (tmp_path / "y.npz").exists()


# --- Palette's reader -----------------------------------------------------------


def _rewrite(path, out, mutate):
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    mutate(arrays)
    with out.open("wb") as handle:
        np.savez(handle, **arrays)
    return out


def test_reader_refuses_a_payload_that_differs_from_its_header(intermediate, tmp_path):
    def flip(arrays):
        arrays["fish__score"] = arrays["fish__score"] + np.float32(0.01)

    tampered = _rewrite(intermediate, tmp_path / "t.npz", flip)
    with pytest.raises(pmi.SeedIntermediateError, match="payload digest"):
        pmi.read_seed_intermediate(tampered)


def test_reader_refuses_missing_arrays_and_foreign_files(intermediate, tmp_path):
    tampered = _rewrite(intermediate, tmp_path / "t.npz", lambda a: a.pop("eye__prob"))
    with pytest.raises(pmi.SeedIntermediateError, match="missing"):
        pmi.read_seed_intermediate(tampered)
    junk = tmp_path / "junk.npz"
    junk.write_bytes(b"not a zip")
    with pytest.raises(pmi.SeedIntermediateError, match="readable"):
        pmi.read_seed_intermediate(junk)


# --- the probe ------------------------------------------------------------------


def test_probe_returns_the_files_sha256_for_the_sealed_crop_run(store, intermediate):
    digest = probes.VALIDATORS["promptable_mask_seed_intermediate"](_probe_values(store, intermediate))
    assert digest == hashlib.sha256(intermediate.read_bytes()).hexdigest()
    assert len(digest) == 64 and digest == digest.lower()


def test_probe_refuses_a_row_signature_that_differs_from_the_crop_run(store, intermediate):
    crop = zarr.open_group(str(store), mode="r+", use_consolidated=False)["crop_runs"][fx.CROP_RUN]
    signature = np.asarray(crop["source_row_signature"][:])
    signature[3, 0] ^= 0xFF
    crop["source_row_signature"][:] = signature
    with pytest.raises(probes.ProbeNotSatisfied, match="at row 3"):
        probes.promptable_mask_seed_intermediate(_probe_values(store, intermediate))


def test_probe_refuses_an_intermediate_with_another_row_count(tmp_path):
    small = fx.make_store(tmp_path / "small.zarr", rows=4)
    big = fx.make_store(tmp_path / "big.zarr", rows=5)
    path = tmp_path / "small.npz"
    fx.write_intermediate(small, path)
    # Re-point the header at the big store so only the row count differs.
    def repoint(arrays):
        import json
        header = json.loads(arrays[pmi.HEADER_KEY].tobytes().decode())
        header["store_path"] = str(big)
        arrays[pmi.HEADER_KEY] = np.frombuffer(json.dumps(header).encode(), np.uint8).copy()

    moved = _rewrite(path, tmp_path / "moved.npz", repoint)
    with pytest.raises(probes.ProbeNotSatisfied, match="4 rows"):
        probes.promptable_mask_seed_intermediate(_probe_values(big, moved))


def test_probe_refuses_another_store_crop_run_or_an_absent_file(store, intermediate, tmp_path):
    other = fx.make_store(tmp_path / "other.zarr")
    with pytest.raises(probes.ProbeNotSatisfied, match="made from store"):
        probes.promptable_mask_seed_intermediate(_probe_values(other, intermediate))
    with pytest.raises(probes.ProbeNotSatisfied, match="crop run is absent"):
        probes.promptable_mask_seed_intermediate(_probe_values(store, intermediate, "crop_999"))
    with pytest.raises(probes.ProbeNotSatisfied, match="absent"):
        probes.promptable_mask_seed_intermediate(_probe_values(store, tmp_path / "none.npz"))
