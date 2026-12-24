import pytest


@pytest.fixture(autouse=True)
def separate_diary(tmp_path, monkeypatch):
    """No test may write to the user's own diary."""
    from core import diary
    monkeypatch.setattr(diary, "DIR", tmp_path / "diary")
