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


@pytest.fixture
def bare_localhost(aiida_computer_local):
    """A direct-scheduler computer without `default_mpiprocs_per_machine`, as `compute apply`
    creates it. AiiDA fills that default into a builder's resources before validating them, so a
    computer that has one hides builds that reach the plugin without the operator's options."""
    computer = aiida_computer_local(label="bare-localhost")
    computer.set_default_mpiprocs_per_machine(None)
    return computer
