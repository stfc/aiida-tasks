"""The kernel names no engine and no code role (handoff sections 3.1 and 12).

The kernel is every .py file under src/aiida_tasks/ except tasks/, transports/ and presets/. Files
are scanned as text, because comments and docstrings are how a module describes itself. Two rules:

1. Engine words. md, mlip, janus, exafs, feff, qe, pw, vasp, mace, and "quantum espresso" (any
   separator), matched case-insensitively as whole tokens. A token is delimited by anything that
   is not a letter or digit, so `MD_TASK_ID` and `aiida_feff` match, while `cmd`, `pwd` and `md5`
   do not. A `.md` file extension (`handoff.md`) is not an engine name and does not match.
2. Code roles. A string literal equal to a role a task declares: the names in `code_roles` and
   `optional_code_roles`, and the values of `*_ROLE` constants, read from tasks/*.py. Only the
   exact quoted literal matches, so "python -m" does not, but "python" does.

The whitelist is empty: nothing in the kernel currently needs an exception.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "src" / "aiida_tasks"
NOT_KERNEL = ("tasks", "transports", "presets")
ENGINE_WORDS = ("md", "mlip", "janus", "exafs", "feff", "qe", "pw", "vasp", "mace")
ENGINE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:" + "|".join(ENGINE_WORDS) + r"|quantum[ _-]?espresso)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# Not an engine name: the `md` of a file extension such as `handoff.md`.
FILE_EXTENSION_PATTERN = re.compile(r"\.md(?![A-Za-z0-9])")
WHITELIST: frozenset[tuple[str, int]] = frozenset()


def kernel_files() -> list[Path]:
    files = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE)
        if relative.parts[0] in NOT_KERNEL or "__pycache__" in relative.parts:
            continue
        files.append(path)
    return files


def code_roles_declared_by_tasks() -> set[str]:
    roles: set[str] = set()
    for path in sorted((PACKAGE / "tasks").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target, value = node.target, node.value
            else:
                continue
            if not isinstance(target, ast.Name):
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                constants[target.id] = value.value
                if target.id.endswith("_ROLE"):
                    roles.add(value.value)
        for node in ast.walk(tree):
            if not isinstance(node, ast.AnnAssign | ast.Assign):
                continue
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if not (isinstance(target, ast.Name) and "code_roles" in target.id):
                continue
            if isinstance(node.value, ast.Tuple):
                for element in node.value.elts:
                    if isinstance(element, ast.Constant) and isinstance(element.value, str):
                        roles.add(element.value)
                    elif isinstance(element, ast.Name) and element.id in constants:
                        roles.add(constants[element.id])
    return roles


def find_violations() -> list[str]:
    roles = code_roles_declared_by_tasks()
    role_pattern = re.compile(r"""(["'])(""" + "|".join(sorted(roles)) + r""")\1""")
    found: list[str] = []
    for path in kernel_files():
        relative = path.relative_to(PACKAGE).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if (relative, number) in WHITELIST:
                continue
            stripped = FILE_EXTENSION_PATTERN.sub("", line)
            for match in ENGINE_PATTERN.finditer(stripped):
                found.append(f"{relative}:{number}: engine name {match.group(0)!r}")
            if role_pattern is not None:
                for match in role_pattern.finditer(line):
                    found.append(f"{relative}:{number}: code role literal {match.group(0)!r}")
    return found


def test_the_scan_covers_kernel_modules_and_the_task_roles():
    files = {path.relative_to(PACKAGE).as_posix() for path in kernel_files()}
    assert "ops.py" in files
    assert "client.py" in files
    assert not any(name.startswith(("tasks/", "transports/", "presets/")) for name in files)
    assert {"janus", "feff", "python", "pw"} <= code_roles_declared_by_tasks()


@pytest.mark.parametrize(
    "text,matches",
    [
        ("MD_TASK_ID = 'x'", True),
        ("from aiida_feff.data import X", True),
        ("the mlip potential", True),
        ("Quantum-Espresso run", True),
        ("handoff.md", False),
        ("cmd = 1; pwd = 2; md5 = 3", False),
        ("surface and mace-free", True),
    ],
)
def test_the_engine_rule(text, matches):
    stripped = FILE_EXTENSION_PATTERN.sub("", text)
    assert bool(ENGINE_PATTERN.search(stripped)) is matches


def test_kernel_names_no_engine_or_code_role():
    assert find_violations() == []
