import pytest


@pytest.fixture(autouse=True)
def _isolated_sx_home(tmp_path_factory, monkeypatch):
    """Keep tests from registering temporary workspaces in the user's ~/.sx/config.json."""
    monkeypatch.setenv("SX_HOME", str(tmp_path_factory.mktemp("sx_home")))
    monkeypatch.setenv("SX_AUTOSYNC", "0")  # runs in shared test workspaces must not sync on their own
    monkeypatch.delenv("SX_EARLY_STOP", raising=False)  # the developer's shell must not change early stopping in tests
