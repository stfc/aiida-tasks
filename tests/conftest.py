import pytest

pytest_plugins = ["aiida.tools.pytest_fixtures"]


@pytest.fixture
def dummy_model(tmp_path, monkeypatch):
    """Replace the MACE download with a local placeholder file."""
    from aiida_mlip.data.model import ModelData

    path = tmp_path / "dummy.model"
    path.write_bytes(b"not a real model")

    def fake_from_uri(uri, architecture, **kwargs):
        return ModelData.from_local(path, architecture=architecture)

    monkeypatch.setattr(ModelData, "from_uri", fake_from_uri)
    return path
