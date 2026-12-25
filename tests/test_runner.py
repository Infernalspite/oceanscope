import os

import pytest

from oceandata import runner
from oceandata.runner import Job, claim, execute, run_jobs


def test_only_one_run_can_hold_the_lock(tmp_path):
    first = claim(tmp_path / "a.lock")
    assert first is not None
    assert claim(tmp_path / "a.lock") is None
    first.close()
    second = claim(tmp_path / "a.lock")
    assert second is not None
    second.close()


def test_result_appears_only_when_complete(tmp_path):
    job = Job("x", tmp_path / "out.txt", lambda path: path.write_text("done"))
    assert not job.done
    execute(job)
    assert job.done and job.target.read_text() == "done"


def test_a_failed_job_leaves_no_finished_file(tmp_path):
    def broken(path):
        path.write_text("half")
        raise OSError("connection lost")

    job = Job("x", tmp_path / "out.txt", broken)
    with pytest.raises(OSError, match="connection lost"):
        execute(job, attempts=2, pause=0)
    assert not job.done


def stored_bytes(path):
    """What the file takes on disk, which is less than its length when Windows holds it compressed."""
    import ctypes

    high = ctypes.c_ulong()
    low = ctypes.windll.kernel32.GetCompressedFileSizeW(str(path), ctypes.byref(high))
    return (high.value << 32) + low


@pytest.mark.skipif(os.name != "nt", reason="uses NTFS compression")
@pytest.mark.parametrize(("source", "compressed"), [("incois", True), ("argo", True), ("ostia", False)])
def test_only_uncompressed_sources_are_stored_compressed(tmp_path, source, compressed):
    content = b"27.5,27.4,27.1\n" * 200_000
    job = Job(source, tmp_path / "grid.nc", lambda path: path.write_bytes(content))
    execute(job)
    assert job.target.read_bytes() == content
    assert (stored_bytes(job.target) < len(content) / 2) is compressed


@pytest.mark.skipif(os.name != "nt", reason="uses NTFS compression")
def test_a_new_run_compresses_files_left_at_full_size(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "DATA", tmp_path)  # the run's log goes here
    content = b"27.5,27.4,27.1\n" * 200_000
    (tmp_path / "grid.nc").write_bytes(content)
    assert run_jobs("x", [Job("incois", tmp_path / "grid.nc", lambda path: None)], workers=1) == 0
    assert (tmp_path / "grid.nc").read_bytes() == content
    assert stored_bytes(tmp_path / "grid.nc") < len(content) / 2


def test_each_process_writes_its_own_temporary_file(tmp_path):
    used = []

    def run(path):
        used.append(path.name)
        path.write_text("done")

    execute(Job("x", tmp_path / "out.txt", run))
    assert used == [f"out.txt.{os.getpid()}.part"]
    assert [p.name for p in tmp_path.iterdir()] == ["out.txt"]
