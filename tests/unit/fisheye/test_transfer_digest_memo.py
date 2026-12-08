"""Verify-once within one intake job: hash each unchanged file once, stat identity after.

Every refusal the hashing primitive made before the memo still fires with it:
a rewritten, truncated, appended, replaced, deleted or symlinked artifact is
read again (or refused) because its stat signature moved. The memo is opt-in,
bounded to its block and thread, and never persisted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading
import time

import pytest

from fisheye.shared import recording_transfer_snapshot as transfer
from fisheye.utils import organize_transfer_recordings as organizer

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/recording_transfer_v2"


class _Reads(list):
    """Names of the files whose bytes were actually read, in order."""

    def __init__(self):
        super().__init__()
        self.signatures: list[tuple] = []


@pytest.fixture
def reads(monkeypatch):
    seen = _Reads()
    real = transfer._sha256_of_regular_file

    def counting(path, relative, before):
        seen.append(Path(relative).name)
        seen.signatures.append(transfer._stat_signature(before))
        return real(path, relative, before)

    monkeypatch.setattr(transfer, "_sha256_of_regular_file", counting)
    return seen


@pytest.fixture
def parses(monkeypatch):
    """Names of the metadata files whose rows were actually parsed, in order."""

    seen: list[str] = []
    real = transfer._frame_map_rows

    def counting(path, kind, previous, crop_offset, on_row, **kwargs):
        seen.append(Path(path).name)
        return real(path, kind, previous, crop_offset, on_row, **kwargs)

    monkeypatch.setattr(transfer, "_frame_map_rows", counting)
    return seen


@pytest.fixture(autouse=True)
def _files_have_settled(monkeypatch):
    """Fixture files were written moments ago; the job's clock says they settled."""

    monkeypatch.setattr(transfer, "_now_ns", lambda: time.time_ns() + 3600 * 10**9)


def _next_timestamp_tick(path: Path) -> None:
    """Return once the filesystem clock has moved past ``path``'s ctime."""

    reference = path.lstat().st_ctime_ns
    probe = path.parent / ".tick"
    while True:
        probe.write_bytes(b"")
        if probe.lstat().st_ctime_ns > reference:
            probe.unlink()
            return
        time.sleep(0.002)


@pytest.fixture(autouse=True)
def _placeholder_media_sync_assessment(monkeypatch):
    from fisheye.diagnostics.video import container

    monkeypatch.setattr(
        container,
        "check_hevc_keyframe_flags",
        lambda path, **_: {
            "schema_id": "palette.video.sync_sample_assessment.v1",
            "codec": "h264",
            "container_inspection_status": "ok",
            "sync_sample_proof": "container_declared",
            "message": "placeholder media",
        },
    )


def _artifact(tmp_path: Path, data: bytes = b"exact bytes\n") -> tuple[Path, str]:
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.json").write_bytes(data)
    return root, "a.json"


def _bump_ctime_only(path: Path) -> None:
    mode = path.stat().st_mode
    os.chmod(path, mode ^ 0o001)
    os.chmod(path, mode)


# ------------------------------------------------------------- the primitive


def test_outside_a_memo_every_call_reads_the_bytes(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    first = transfer.file_ref(root, rel)
    assert transfer.file_ref(root, rel) == transfer.file_ref(root, rel) == first
    assert reads == ["a.json"] * 3
    assert transfer.active_digest_memo() is None


def test_inside_a_memo_an_unchanged_file_is_read_once(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        first = transfer.file_ref(root, rel)
        assert transfer.file_ref(root, rel) == transfer.file_ref(root, rel) == first
        assert (memo.hits, memo.misses) == (2, 1)
    assert reads == ["a.json"]
    # Bounded to the block: afterwards the bytes are read again.
    assert transfer.file_ref(root, rel) == first
    assert reads == ["a.json"] * 2


def test_a_hard_linked_copy_shares_one_digest(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo():
        first = transfer.file_ref(root, rel)
        _next_timestamp_tick(root / rel)
        os.link(root / rel, root / "copy.json")  # link count moved: ctime moved
        copy = transfer.file_ref(root, "copy.json")
        again = transfer.file_ref(root, rel)
        assert copy["sha256"] == again["sha256"] == first["sha256"]
        # One more read for the new ctime, shared by both names.
        assert reads == ["a.json", "copy.json"]


@pytest.mark.parametrize(
    "tamper",
    ["rewrite_same_size", "truncate", "append", "replace_inode", "rewrite_restored_mtime"],
)
def test_a_changed_file_is_read_again_and_its_new_digest_reported(tmp_path, reads, tamper):
    root, rel = _artifact(tmp_path)
    path = root / rel
    before = path.stat()
    with transfer.digest_memo():
        original = transfer.file_ref(root, rel)
        _next_timestamp_tick(path)
        data = path.read_bytes()
        if tamper == "rewrite_same_size":
            changed = bytearray(data)
            changed[0] ^= 0xFF
            path.write_bytes(bytes(changed))
        elif tamper == "truncate":
            path.write_bytes(data[:-1])
        elif tamper == "append":
            path.write_bytes(data + b"!")
        elif tamper == "replace_inode":
            path.unlink()
            path.write_bytes(data[::-1])
        else:
            changed = bytearray(data)
            changed[-2] ^= 0x01
            path.write_bytes(bytes(changed))
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            assert path.stat().st_mtime_ns == before.st_mtime_ns  # mtime forged
        current = transfer.file_ref(root, rel)
    assert current["sha256"] != original["sha256"]
    assert reads == ["a.json", "a.json"]


def test_a_permission_change_rereads_and_agrees(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo():
        original = transfer.file_ref(root, rel)
        _next_timestamp_tick(root / rel)
        _bump_ctime_only(root / rel)
        assert transfer.file_ref(root, rel) == original
    assert reads == ["a.json", "a.json"]


def test_a_symlink_or_missing_artifact_is_refused_with_a_warm_memo(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo():
        transfer.file_ref(root, rel)
        (root / rel).unlink()
        with pytest.raises(FileNotFoundError):
            transfer.file_ref(root, rel)
        (root / "target.json").write_bytes(b"other\n")
        os.symlink("target.json", root / rel)
        with pytest.raises(ValueError, match="not a regular artifact"):
            transfer.file_ref(root, rel)
        (root / rel).unlink()
        (root / rel).mkdir()
        with pytest.raises(ValueError, match="not a regular artifact"):
            transfer.file_ref(root, rel)
    assert reads == ["a.json"]


def test_replaced_during_open_is_still_refused(tmp_path, reads, monkeypatch):
    root, rel = _artifact(tmp_path)
    path = root / rel
    real_open = Path.open

    def swap_then_open(self, *args, **kwargs):
        if self == path:
            monkeypatch.setattr(Path, "open", real_open)
            data = self.read_bytes()
            self.unlink()
            (self.parent / "fresh.json").write_bytes(data + b"\n")
            os.rename(self.parent / "fresh.json", self)
        return real_open(self, *args, **kwargs)

    with transfer.digest_memo():
        monkeypatch.setattr(Path, "open", swap_then_open)
        with pytest.raises(ValueError, match="replaced during open|mutated while hashing"):
            transfer.file_ref(root, rel)


def test_the_memo_is_per_thread_unless_shared(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    results: dict[str, object] = {}

    def unshared():
        results["unshared_memo"] = transfer.active_digest_memo()
        results["unshared"] = transfer.file_ref(root, rel)

    def shared(memo):
        with transfer.digest_memo_shared(memo):
            results["shared_memo"] = transfer.active_digest_memo()
            results["shared"] = transfer.file_ref(root, rel)
        results["after_shared"] = transfer.active_digest_memo()

    with transfer.digest_memo() as memo:
        first = transfer.file_ref(root, rel)
        for worker in (threading.Thread(target=unshared), threading.Thread(target=shared, args=(memo,))):
            worker.start()
            worker.join()
    assert results["unshared_memo"] is None and results["unshared"] == first
    assert results["shared_memo"] is memo and results["shared"] == first
    assert results["after_shared"] is None
    assert reads == ["a.json", "a.json"]  # the unshared thread read; the shared one did not


def test_nested_memos_are_independent_and_restore_the_outer_one(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as outer:
        transfer.file_ref(root, rel)
        with transfer.digest_memo() as inner:
            assert inner is not outer and transfer.active_digest_memo() is inner
            transfer.file_ref(root, rel)
        assert transfer.active_digest_memo() is outer
        transfer.file_ref(root, rel)
    assert reads == ["a.json", "a.json"]


# ------------------------------------------------------- the whole delivery


def _staging(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURES / "rolling", tmp_path / "staging"))


def test_snapshot_verification_under_a_memo_is_the_fresh_verification(tmp_path, reads):
    root = _staging(tmp_path)
    fresh = transfer.verify_transfer_snapshot(root)
    fresh_reads = len(reads)
    reads.clear()
    with transfer.digest_memo():
        first = transfer.verify_transfer_snapshot(root)
        first_reads = len(reads)
        second = transfer.verify_transfer_snapshot(root)
    assert (first.snapshot_id, first.snapshot) == (second.snapshot_id, second.snapshot)
    assert (first.snapshot_id, first.snapshot) == (fresh.snapshot_id, fresh.snapshot)
    assert first.content_verification == fresh.content_verification
    # Verification reads every inventory file twice (build, then close the
    # observation window); the memo reads each file once per verification
    # block and the second verification reads nothing.
    assert len(reads) == first_reads == fresh_reads // 2


def test_a_source_change_between_verifications_is_still_refused(tmp_path, reads):
    root = _staging(tmp_path)
    with transfer.digest_memo():
        transfer.verify_transfer_snapshot(root)
        session = root / "recording_session.json"
        data = bytearray(session.read_bytes())
        data[data.index(b"{") + 1 : data.index(b"{") + 1] = b" "
        session.write_bytes(bytes(data))  # same JSON, other bytes
        with pytest.raises(transfer.TransferSnapshotError):
            transfer.verify_transfer_snapshot(root)


def test_organizing_under_a_memo_reports_the_fresh_digests_and_reads_each_file_at_most_twice(
    tmp_path, reads, monkeypatch
):
    source = _staging(tmp_path)
    monkeypatch.setattr(
        organizer,
        "_verify_parent_imports",
        lambda *args, **kwargs: {"fixture": "admission_stub_not_authority_evidence"},
    )
    reported: list[tuple[Path, str, dict]] = []
    real_file_ref = transfer.file_ref

    def recording(root, relative):
        result = real_file_ref(root, relative)
        reported.append((Path(root), relative, result))
        return result

    monkeypatch.setattr(organizer, "file_ref", recording)
    monkeypatch.setattr(transfer, "file_ref", recording)

    with transfer.digest_memo() as memo:
        plan = organizer.build_transfer_organization_plan(
            source, destination_root=tmp_path / "recordings"
        )
        organizer.prepare_transfer_parent_recordings(plan)
        result = organizer.finalize_transfer_staging(plan)
    assert result["status"] == "complete"
    assert memo.hits > memo.misses > 0
    signatures = list(reads.signatures)
    names = list(reads)

    # Every digest the organizer saw is the digest of the bytes on disk now
    # (or, for retired staging names, of the organized copy that outlived them).
    monkeypatch.setattr(transfer, "file_ref", real_file_ref)
    for root, relative, seen in reported:
        if not (root / relative).exists():
            continue
        assert real_file_ref(root, relative) == seen, relative

    # One read per (inode, size, mtime, ctime), and for a delivered file that
    # is one read in all: it is read when planned, and the digest is carried
    # across each hard link, mode change and the retirement unlink this job
    # made itself (28 and more reads per file without the memo).
    assert len(signatures) == len(set(signatures)), names
    per_inode: dict[tuple, int] = {}
    for signature in signatures:
        per_inode[signature[:2]] = per_inode.get(signature[:2], 0) + 1
    assert max(per_inode.values()) <= 4, per_inode
    inventory = {p.lstat().st_ino for p in (tmp_path / "recordings").rglob("*") if p.is_file()}
    delivered = {key: n for key, n in per_inode.items() if key[1] in inventory}
    assert delivered and set(delivered.values()) == {1}, delivered
    assert memo.carried > 0 and memo.not_carried == 0


def test_organizing_without_a_memo_reads_every_file_on_every_pass(tmp_path, reads, monkeypatch):
    source = _staging(tmp_path)
    monkeypatch.setattr(
        organizer,
        "_verify_parent_imports",
        lambda *args, **kwargs: {"fixture": "admission_stub_not_authority_evidence"},
    )
    plan = organizer.build_transfer_organization_plan(
        source, destination_root=tmp_path / "recordings"
    )
    organizer.prepare_transfer_parent_recordings(plan)
    organizer.finalize_transfer_staging(plan)
    assert reads.count("recording_session.json") >= 6


def test_organizer_refuses_a_copy_rewritten_under_a_warm_memo(tmp_path, reads, monkeypatch):
    source = _staging(tmp_path)
    monkeypatch.setattr(
        organizer,
        "_verify_parent_imports",
        lambda *args, **kwargs: {"fixture": "admission_stub_not_authority_evidence"},
    )
    with transfer.digest_memo():
        plan = organizer.build_transfer_organization_plan(
            source, destination_root=tmp_path / "recordings"
        )
        organizer.prepare_transfer_parent_recordings(plan)
        target = next(
            organizer._parent_directory(plan, t["recording_id"]) / t["relative_path"]
            for item in plan["files"]
            if item["source"]["path"].endswith("_full.csv")
            for t in item["destinations"]
        )
        before = target.stat()
        _next_timestamp_tick(target)
        data = bytearray(target.read_bytes())
        data[-2] ^= 0x01
        os.chmod(target, before.st_mode | 0o200)
        target.write_bytes(bytes(data))  # same size; mtime restored below
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        with pytest.raises(ValueError, match="differs"):
            organizer.finalize_transfer_staging(plan)
    assert json.loads((tmp_path / "recordings").joinpath(
        organizer._state_directory(plan).relative_to(tmp_path / "recordings"),
        "organization_state.json",
    ).read_bytes())["status"] != "complete"


def test_a_file_written_moments_ago_is_not_memoized(tmp_path, reads, monkeypatch):
    monkeypatch.setattr(transfer, "_now_ns", time.time_ns)  # the real clock
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        first = transfer.file_ref(root, rel)
        assert transfer.file_ref(root, rel) == first
        assert memo.unsettled == 2 and memo.hits == 0
    assert reads == ["a.json", "a.json"]
    # Once the file has settled it is memoized like any other.
    monkeypatch.setattr(transfer, "_now_ns", lambda: time.time_ns() + transfer.DIGEST_MEMO_SETTLE_NS)
    with transfer.digest_memo() as memo:
        assert transfer.file_ref(root, rel) == transfer.file_ref(root, rel) == first
        assert (memo.hits, memo.misses, memo.unsettled) == (1, 1, 0)
    assert reads == ["a.json"] * 3


# ------------------------------------------- carrying across own operations


def test_carry_keeps_the_digest_across_an_own_mode_change(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        first = transfer.file_ref(root, rel)
        before = (root / rel).lstat()
        _next_timestamp_tick(root / rel)
        _bump_ctime_only(root / rel)
        after = (root / rel).lstat()
        assert after.st_ctime_ns != before.st_ctime_ns
        assert memo.carry(before, after, rel) is True
        assert transfer.file_ref(root, rel) == first
        assert (memo.hits, memo.misses, memo.carried, memo.not_carried) == (1, 1, 1, 0)
        report = memo.report()
        assert (report["carried"], report["not_carried"]) == (1, 0)
    assert reads == ["a.json"]


def test_carry_keeps_the_digest_across_an_own_hard_link_for_both_names(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        first = transfer.file_ref(root, rel)
        before = (root / rel).lstat()
        _next_timestamp_tick(root / rel)
        os.link(root / rel, root / "copy.json")
        assert transfer.carry_digest(before, (root / "copy.json").lstat(), rel)
        assert transfer.file_ref(root, "copy.json") == {**first, "path": "copy.json"}
        assert transfer.file_ref(root, rel) == first
        assert (memo.hits, memo.misses) == (2, 1)
    assert reads == ["a.json"]


def test_carry_keeps_a_frame_map_bound_to_the_same_signature(tmp_path, parses):
    path = _metadata(tmp_path)
    with transfer.digest_memo() as memo:
        first = transfer.frame_map(path, "full", 0, 0)
        before = path.lstat()
        _next_timestamp_tick(path)
        _bump_ctime_only(path)
        # Carrying needs a digest entry for the inode; a frame map alone is not one.
        assert memo.carry(before, path.lstat(), path.name) is False
        transfer.file_ref(path.parent, path.name)
        before = path.lstat()
        _next_timestamp_tick(path)
        _bump_ctime_only(path)
        assert memo.carry(before, path.lstat(), path.name) is True
        # The frame map was bound to an older signature than the digest: not carried.
        assert transfer.frame_map(path, "full", 0, 0) == first
        assert (memo.frame_map_hits, memo.frame_map_misses) == (0, 2)
        # Now both are bound to the current signature and both are carried.
        before = path.lstat()
        _next_timestamp_tick(path)
        _bump_ctime_only(path)
        assert memo.carry(before, path.lstat(), path.name) is True
        assert transfer.frame_map(path, "full", 0, 0) == first
        assert (memo.frame_map_hits, memo.frame_map_misses) == (1, 2)
    assert parses == [path.name, path.name]


def _rewrite_same_size_keep_mtime(path: Path) -> None:
    info = path.lstat()
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    path.write_bytes(bytes(data))
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(lambda p: p.write_bytes(b"other bytes!\n"), id="rewritten"),
        pytest.param(lambda p: p.write_bytes(b"short\n"), id="truncated"),
        pytest.param(
            lambda p: (p.unlink(), p.write_bytes(b"exact bytes\n")), id="replaced-inode"
        ),
    ],
)
def test_carry_refuses_when_the_inode_size_or_mtime_differ(tmp_path, reads, tamper):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        transfer.file_ref(root, rel)
        before = (root / rel).lstat()
        _next_timestamp_tick(root / rel)
        tamper(root / rel)
        assert memo.carry(before, (root / rel).lstat(), rel) is False
        assert memo.not_carried == 1
        transfer.file_ref(root, rel)  # read again, as before this change
    assert reads == ["a.json", "a.json"]


def test_carry_refuses_a_before_stat_the_digest_is_not_bound_to(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    (root / "b.json").write_bytes(b"never hashed\n")
    with transfer.digest_memo() as memo:
        transfer.file_ref(root, rel)
        _next_timestamp_tick(root / rel)
        _bump_ctime_only(root / rel)  # moved after verification, not observed by us
        before = (root / rel).lstat()
        _next_timestamp_tick(root / rel)
        _bump_ctime_only(root / rel)
        assert memo.carry(before, (root / rel).lstat(), rel) is False
        unknown = (root / "b.json").lstat()
        assert memo.carry(unknown, unknown, "b.json") is False
        assert memo.not_carried == 1  # an inode that was never memoized is not an anomaly
        transfer.file_ref(root, rel)
    assert reads == ["a.json", "a.json"]
    assert transfer.carry_digest(before, before, rel) is False  # no memo: nothing to carry


def _organize_with_link_hook(tmp_path, monkeypatch, hook):
    """Run a delivery whose ``os.link`` calls ``hook(source)`` first."""

    source = _staging(tmp_path)
    monkeypatch.setattr(
        organizer,
        "_verify_parent_imports",
        lambda *args, **kwargs: {"fixture": "admission_stub_not_authority_evidence"},
    )
    real_link = os.link

    def hooked(src, dst, *args, **kwargs):
        if Path(src).name.endswith("_full.csv") and not Path(dst).exists():
            hook(Path(src))
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "link", hooked)
    with transfer.digest_memo():
        plan = organizer.build_transfer_organization_plan(
            source, destination_root=tmp_path / "recordings"
        )
        organizer.prepare_transfer_parent_recordings(plan)


def test_organizer_refuses_a_source_rewritten_between_its_check_and_the_link(
    tmp_path, reads, monkeypatch
):
    def rewrite(path: Path) -> None:
        _next_timestamp_tick(path)
        data = bytearray(path.read_bytes())
        data[-2] ^= 0x01
        path.write_bytes(bytes(data))  # same size; the mtime moved

    with pytest.raises(ValueError, match="differs"):
        _organize_with_link_hook(tmp_path, monkeypatch, rewrite)


def test_organizer_refuses_a_source_replaced_between_its_check_and_the_link(
    tmp_path, reads, monkeypatch
):
    def replace(path: Path) -> None:
        data = bytearray(path.read_bytes())
        data[-2] ^= 0x01
        path.unlink()
        path.write_bytes(bytes(data))

    with pytest.raises(ValueError, match="differs"):
        _organize_with_link_hook(tmp_path, monkeypatch, replace)


# ------------------------------------------------------- unsettled entries


def test_unsettled_entries_are_described_by_path_and_age(tmp_path, reads, monkeypatch):
    monkeypatch.setattr(transfer, "_now_ns", time.time_ns)  # the real clock
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        transfer.file_ref(root, rel)
        transfer.file_ref(root, rel)
        report = memo.report()
    assert (report["hits"], report["misses"], report["unsettled"]) == (0, 2, 2)
    assert report["unsettled_files"] == 1
    assert [entry["path"] for entry in report["unsettled_sample"]] == [rel, rel]
    ages = [entry["age_s"] for entry in report["unsettled_sample"]]
    assert all(0 <= age < transfer.DIGEST_MEMO_SETTLE_NS / 10**9 for age in ages)
    assert report["unsettled_age_s"] == {"min": min(ages), "max": max(ages)}
    assert report["frame_maps"] == {"hits": 0, "misses": 0, "unsettled": 0}
    assert list(report)[:3] == ["hits", "misses", "unsettled"]


def test_the_sample_is_bounded_and_the_counts_are_not(tmp_path, reads, monkeypatch):
    monkeypatch.setattr(transfer, "_now_ns", time.time_ns)
    monkeypatch.setattr(transfer, "UNSETTLED_SAMPLE_SIZE", 3)
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        for _ in range(5):
            transfer.file_ref(root, rel)
        report = memo.report()
    assert report["unsettled"] == 5 and len(report["unsettled_sample"]) == 3


def test_a_settled_memo_reports_no_unsettled_detail(tmp_path, reads):
    root, rel = _artifact(tmp_path)
    with transfer.digest_memo() as memo:
        transfer.file_ref(root, rel)
        report = memo.report()
    assert report["unsettled"] == 0 and report["unsettled_files"] == 0
    assert report["unsettled_age_s"] is None and report["unsettled_sample"] == []


# ------------------------------------------------------------- frame maps


def _metadata(tmp_path: Path) -> Path:
    source = FIXTURES / "rolling/clips/clip_0000/Cam02010093_full.csv"
    path = tmp_path / source.name
    shutil.copyfile(source, path)
    return path


def test_outside_a_memo_every_frame_map_parses_the_rows(tmp_path, parses):
    path = _metadata(tmp_path)
    first = transfer.frame_map(path, "full", 0, 0)
    assert transfer.frame_map(path, "full", 0, 0) == first
    assert parses == [path.name, path.name]


def test_inside_a_memo_an_unchanged_frame_map_is_parsed_once(tmp_path, parses):
    path = _metadata(tmp_path)
    fresh = transfer.frame_map(path, "full", 0, 0)
    parses.clear()
    with transfer.digest_memo() as memo:
        first = transfer.frame_map(path, "full", 0, 0)
        second = transfer.frame_map(path, "full", 0, 0)
        assert (memo.frame_map_hits, memo.frame_map_misses) == (1, 1)
    assert first == second == fresh
    assert parses == [path.name]
    # The caller owns its copy: mutating one result never changes a later one.
    first["frame_count"] = -1
    with transfer.digest_memo():
        assert transfer.frame_map(path, "full", 0, 0) == fresh


def test_the_arguments_are_part_of_the_frame_map_key(tmp_path, parses):
    path = _metadata(tmp_path)
    with transfer.digest_memo():
        first = transfer.frame_map(path, "full", 0, 0)
        with pytest.raises(transfer.TransferSnapshotError):
            transfer.frame_map(path, "full", first["last_recording_frame_id"], 0)
        with pytest.raises(transfer.TransferSnapshotError):
            transfer.frame_map(path, "crop", 0, 0)
    assert parses == [path.name] * 3


def test_a_row_callback_always_streams_the_rows(tmp_path, parses):
    path = _metadata(tmp_path)
    streamed: list[int] = []
    with transfer.digest_memo() as memo:
        first = transfer.frame_map(path, "full", 0, 0)
        again = transfer.frame_map(path, "full", 0, 0, on_row=lambda *row: streamed.append(row[1]))
        assert (memo.frame_map_hits, memo.frame_map_misses) == (0, 1)
    assert first == again and len(streamed) == first["frame_count"]
    assert parses == [path.name, path.name]


def test_a_rewritten_metadata_file_is_parsed_again(tmp_path, parses):
    path = _metadata(tmp_path)
    with transfer.digest_memo():
        first = transfer.frame_map(path, "full", 0, 0)
        _next_timestamp_tick(path)
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:-1]))  # one row fewer
        second = transfer.frame_map(path, "full", 0, 0)
    assert second["frame_count"] == first["frame_count"] - 1
    assert parses == [path.name, path.name]


def test_a_frame_map_of_a_file_written_moments_ago_is_not_memoized(tmp_path, parses, monkeypatch):
    monkeypatch.setattr(transfer, "_now_ns", time.time_ns)
    path = _metadata(tmp_path)
    with transfer.digest_memo() as memo:
        assert transfer.frame_map(path, "full", 0, 0) == transfer.frame_map(path, "full", 0, 0)
        report = memo.report()
    assert report["frame_maps"] == {"hits": 0, "misses": 2, "unsettled": 2}
    assert report["unsettled_files"] == 1 and report["unsettled_sample"][0]["path"] == str(path)
    assert parses == [path.name, path.name]


def test_snapshot_verification_under_a_memo_parses_each_frame_map_once(tmp_path, parses):
    root = _staging(tmp_path)
    fresh = transfer.verify_transfer_snapshot(root)
    fresh_parses = sorted(parses)
    assert fresh_parses  # every clip output's metadata is validated
    parses.clear()
    with transfer.digest_memo():
        first = transfer.verify_transfer_snapshot(root)
        assert sorted(parses) == fresh_parses
        second = transfer.verify_transfer_snapshot(root)
        assert sorted(parses) == fresh_parses  # nothing parsed again
    assert first.snapshot == second.snapshot == fresh.snapshot


def test_a_changed_metadata_file_under_a_memo_is_refused_by_verification(tmp_path, parses):
    root = _staging(tmp_path)
    with transfer.digest_memo():
        transfer.verify_transfer_snapshot(root)
        path = next(root.rglob("*_full.csv"))
        _next_timestamp_tick(path)
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:-1]))
        with pytest.raises(transfer.TransferSnapshotError):
            transfer.verify_transfer_snapshot(root)


# ------------------------------------------------------- waiting to settle


class _FakeClock:
    """The real clock plus an offset that ``_sleep`` advances instead of waiting."""

    def __init__(self):
        self.offset_ns = 0
        self.sleeps: list[float] = []

    @property
    def now_ns(self) -> int:
        return time.time_ns() + self.offset_ns

    @now_ns.setter
    def now_ns(self, value: int) -> None:
        self.offset_ns = int(value) - time.time_ns()

    def now(self) -> int:
        return self.now_ns

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.offset_ns += int(seconds * 10**9)


@pytest.fixture
def clock(monkeypatch):
    fake = _FakeClock()
    monkeypatch.setattr(transfer, "_now_ns", fake.now)
    monkeypatch.setattr(transfer, "_sleep", fake.sleep)
    return fake


def test_outside_a_memo_nothing_waits(tmp_path, clock):
    root, rel = _artifact(tmp_path)
    assert transfer.wait_until_settled((root / rel).lstat().st_ctime_ns) == 0.0
    assert clock.sleeps == []


def test_the_wait_covers_only_the_rest_of_the_window(tmp_path, clock):
    root, rel = _artifact(tmp_path)
    ctime = (root / rel).lstat().st_ctime_ns
    clock.now_ns = ctime + 3 * 10**9  # linked 3 s ago
    with transfer.digest_memo() as memo:
        waited = transfer.wait_until_settled(ctime, label="delivery")
    assert waited == pytest.approx(2.0, abs=0.5)
    assert clock.sleeps == [waited]
    assert memo.report()["settle_wait_s"] == waited
    assert memo.report()["settle_waits"] == [{"label": "delivery", "waited_s": waited}]
    # The file now counts as settled: its digest is kept on the next read.
    with transfer.digest_memo_shared(memo):
        transfer.file_ref(root, rel)
        transfer.file_ref(root, rel)
    assert (memo.hits, memo.unsettled) == (1, 0)


def test_a_file_that_already_settled_needs_no_wait(tmp_path, clock):
    root, rel = _artifact(tmp_path)
    ctime = (root / rel).lstat().st_ctime_ns
    clock.now_ns = ctime + transfer.DIGEST_MEMO_SETTLE_NS
    with transfer.digest_memo() as memo:
        assert transfer.wait_until_settled(ctime) == 0.0
    assert clock.sleeps == [] and memo.report()["settle_wait_s"] == 0


def test_the_wait_is_bounded_by_the_window_even_for_a_future_ctime(tmp_path, clock):
    with transfer.digest_memo():
        waited = transfer.wait_until_settled(clock.now_ns + 60 * 10**9)
    assert waited == transfer.DIGEST_MEMO_SETTLE_NS / 10**9


def _organize(tmp_path, monkeypatch):
    source = _staging(tmp_path)
    monkeypatch.setattr(
        organizer,
        "_verify_parent_imports",
        lambda *args, **kwargs: {"fixture": "admission_stub_not_authority_evidence"},
    )
    inventory = {p.lstat().st_ino for p in source.rglob("*") if p.is_file()}
    with transfer.digest_memo() as memo:
        plan = organizer.build_transfer_organization_plan(
            source, destination_root=tmp_path / "recordings"
        )
        organizer.prepare_transfer_parent_recordings(plan)
        result = organizer.finalize_transfer_staging(plan)
    assert result["status"] == "complete"
    return memo, inventory


def test_materializing_waits_once_after_the_last_link_and_the_next_pass_keeps_every_digest(
    tmp_path, reads, monkeypatch, clock
):
    reads_before_wait: list[int] = []
    fake_sleep = clock.sleep
    monkeypatch.setattr(
        transfer, "_sleep", lambda s: (reads_before_wait.append(len(reads)), fake_sleep(s))
    )
    memo, inventory = _organize(tmp_path, monkeypatch)
    report = memo.report()
    assert len(clock.sleeps) == 1 and 0 < clock.sleeps[0] <= transfer.DIGEST_MEMO_SETTLE_NS / 10**9
    assert report["settle_wait_s"] == clock.sleeps[0]
    assert report["settle_waits"][0]["label"] == "staging"
    # After the pause no delivered file is hashed without its digest being
    # kept: each (inode, size, mtime, ctime) of the inventory read after the
    # wait is read exactly once. (Retirement moves the ctime again, once.)
    after_wait = [s for s in reads.signatures[reads_before_wait[0]:] if s[1] in inventory]
    assert after_wait and len(after_wait) == len(set(after_wait))
    assert report["frame_maps"]["hits"] > 0


def test_without_the_wait_the_same_delivery_hashes_linked_files_again(
    tmp_path, reads, monkeypatch, clock
):
    reads_before_wait: list[int] = []
    monkeypatch.setattr(
        transfer, "_sleep", lambda s: (reads_before_wait.append(len(reads)), clock.sleeps.append(s))
    )
    memo, inventory = _organize(tmp_path, monkeypatch)
    # The clock did not move, so the post-link passes could keep nothing.
    assert memo.unsettled > 0
    after_wait = [s for s in reads.signatures[reads_before_wait[0]:] if s[1] in inventory]
    assert len(after_wait) > len(set(after_wait))


def test_a_replay_of_an_organized_delivery_does_not_wait(tmp_path, reads, monkeypatch, clock):
    source = _staging(tmp_path)
    monkeypatch.setattr(
        organizer,
        "_verify_parent_imports",
        lambda *args, **kwargs: {"fixture": "admission_stub_not_authority_evidence"},
    )
    plan = organizer.build_transfer_organization_plan(
        source, destination_root=tmp_path / "recordings"
    )
    with transfer.digest_memo():
        organizer.materialize_transfer_organization(plan)
    first = list(clock.sleeps)
    clock.now_ns += transfer.DIGEST_MEMO_SETTLE_NS
    with transfer.digest_memo():
        organizer.materialize_transfer_organization(plan)
    assert len(first) == 1 and clock.sleeps == first


# ------------------------------------------- the parser holds one inode


def test_a_metadata_file_replaced_during_open_is_refused(tmp_path, parses, monkeypatch):
    path = _metadata(tmp_path)
    real_open = Path.open

    held = []  # keeps the first inode alive so the replacement cannot reuse it

    def swap_then_open(self, *args, **kwargs):
        if self == path:
            monkeypatch.setattr(Path, "open", real_open)
            held.append(real_open(self, "rb"))
            data = self.read_bytes()
            self.unlink()
            (self.parent / "fresh.csv").write_bytes(data)  # same bytes, other inode
            os.rename(self.parent / "fresh.csv", self)
        return real_open(self, *args, **kwargs)

    try:
        with transfer.digest_memo():
            monkeypatch.setattr(Path, "open", swap_then_open)
            with pytest.raises(transfer.TransferSnapshotError, match="replaced during open"):
                transfer.frame_map(path, "full", 0, 0)
    finally:
        for stream in held:
            stream.close()


def test_a_metadata_file_rewritten_under_the_parser_is_refused(tmp_path, parses, monkeypatch):
    """Same inode, same size, same rows, new ctime between the stat and the parse.

    The hashed-file primitive refuses this ("mutated while hashing"); the
    frame-map parser now holds the same line instead of silently not memoizing.
    """
    path = _metadata(tmp_path)
    real_rows = transfer._frame_map_rows

    def rewrite_then_parse(p, kind, previous, crop_offset, on_row, **kwargs):
        data = p.read_bytes()
        _next_timestamp_tick(p)
        with p.open("r+b") as stream:
            stream.write(data)
        return real_rows(p, kind, previous, crop_offset, on_row, **kwargs)

    monkeypatch.setattr(transfer, "_frame_map_rows", rewrite_then_parse)
    with transfer.digest_memo():
        with pytest.raises(transfer.TransferSnapshotError, match="mutated while parsing"):
            transfer.frame_map(path, "full", 0, 0)
    # Outside a memo the parser is not asked to hold an inode: it parses as before.
    assert transfer.frame_map(path, "full", 0, 0)["frame_count"] > 0
