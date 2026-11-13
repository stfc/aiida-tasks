"""The pure kernel imports without AiiDA, so a client that never loads a profile can use it."""

import subprocess
import sys
import textwrap

import pytest

PURE_MODULES = (
    "aiida_tasks.models",
    "aiida_tasks.task",
    "aiida_tasks.resolved",
    "aiida_tasks.config",
    "aiida_tasks.policy",
    "aiida_tasks.registry",
    "aiida_tasks.lifecycle",
    "aiida_tasks.plans",
    "aiida_tasks.guidance",
)

CHECK = textwrap.dedent(
    """
    import importlib
    import importlib.abc
    import sys

    class BlockAiiDA(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "aiida" or name.startswith("aiida."):
                raise ImportError(f"aiida is blocked: {name}")
            return None

    sys.meta_path.insert(0, BlockAiiDA())
    for module in sys.argv[1:]:
        importlib.import_module(module)
    assert not any(name == "aiida" or name.startswith("aiida.") for name in sys.modules)
    """
)


@pytest.mark.parametrize("module", PURE_MODULES)
def test_pure_module_imports_without_aiida(module):
    result = subprocess.run(
        [sys.executable, "-c", CHECK, module],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
