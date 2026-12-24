import pytest


@pytest.fixture(autouse=True)
def separate_diary(tmp_path, monkeypatch):
    """No test may write to the user's own diary."""
    from core import diary
    monkeypatch.setattr(diary, "DIR", tmp_path / "diary")


@pytest.fixture(autouse=True, scope="session")
def without_added_reports(tmp_path_factory):
    """Results must not depend on which reports the user has added, and no test may change them."""
    from core import files
    d = tmp_path_factory.mktemp("added"); m = pytest.MonkeyPatch(); m.setattr(files, "_dir", lambda t: d / t); files.passages.cache_clear(); files._index.cache_clear()
    yield
    m.undo()
