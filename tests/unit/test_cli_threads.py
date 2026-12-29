"""The command uses two threads unless told otherwise; the library default stays one."""
import inspect

import pytest

from platefox import PlateRecognizer, cli


@pytest.mark.parametrize(("cores", "extra", "threads"), [
    (8, [], 2), (1, [], 1), (None, [], 1), (8, ["--threads", "1"], 1), (8, ["--threads", "4"], 4)])
def test_threads(monkeypatch, cores, extra, threads):
    seen = {}

    class Stop(Exception):
        pass

    def reader(**kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(cli.os, "cpu_count", lambda: cores)
    monkeypatch.setattr(cli, "PlateRecognizer", reader)
    with pytest.raises(Stop):
        cli.main(["doctor", *extra])
    assert seen["intra_op_num_threads"] == threads


def test_library_default_is_one():
    assert inspect.signature(PlateRecognizer).parameters["intra_op_num_threads"].default == 1
