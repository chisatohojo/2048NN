import json
from pathlib import Path

import pytest

from scripts.verify_phase68 import verify_frozen_manifest, verify_frozen_pyproject


def test_phase68_frozen_configuration_allows_only_known_addition():
    plan = json.loads(Path("configs/phase68-plan.json").read_text())
    digest = plan["source_sha256"]["pyproject.toml"]
    current = Path("pyproject.toml").read_text()
    packages = ["learning_2048_phase610"]
    verify_frozen_pyproject(digest, current, packages)
    for tampered in (
        current.replace('"learning_2048_phase610"', '"unknown_package"'),
        current.replace("requires-python", "requires-python-tampered"),
        current.replace(', "learning_2048_phase610"', ""),
        current.replace(', "learning_2048_phase610"', ', "learning_2048_phase610", "bad"'),
        current.replace(', "learning_2048_phase610"', "").replace(
            '"src/learning_2048"', '"src/learning_2048", "learning_2048_phase610"'
        ),
    ):
        with pytest.raises(ValueError):
            verify_frozen_pyproject(digest, tampered, packages)
    with pytest.raises(ValueError):
        verify_frozen_pyproject("0" * 64, current, packages)
    future = current.replace(
        '"learning_2048_phase610"]',
        '"learning_2048_phase610", "learning_2048_phase612"]',
    )
    verify_frozen_pyproject(digest, future, packages + ["learning_2048_phase612"])
    with pytest.raises(ValueError):
        verify_frozen_pyproject(digest, future, packages)


def test_frozen_manifest_rejects_modified_values():
    path = "configs/phase68-plan.json"
    commit = "38799c698f25019bf3e1e42624082610f2ff860c"
    original = json.loads(Path(path).read_text())
    verify_frozen_manifest(path, commit, original)
    original["game_count"] += 1
    with pytest.raises(ValueError):
        verify_frozen_manifest(path, commit, original)
