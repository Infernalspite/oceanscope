import os

import pytest

from oceandata.runner import Job, claim, execute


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


def test_each_process_writes_its_own_temporary_file(tmp_path):
    used = []

    def run(path):
        used.append(path.name)
        path.write_text("done")

    execute(Job("x", tmp_path / "out.txt", run))
    assert used == [f"out.txt.{os.getpid()}.part"]
    assert [p.name for p in tmp_path.iterdir()] == ["out.txt"]
