"""Check relocated local entrypoints and the helper layout uploaded to Modal."""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def local_upload_path(node, bindings=None):
    """Resolve the constant repository paths used by Modal image declarations."""
    bindings = bindings or {}
    if isinstance(node, ast.Name) and node.id in bindings:
        return bindings[node.id]
    if isinstance(node, ast.Name) and node.id in {"HERE", "ROOT"}:
        return ROOT
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return Path(local_upload_path(node.left, bindings)) / local_upload_path(node.right, bindings)
    raise AssertionError(f"Unsupported local upload expression: {ast.unparse(node)}")


def image_upload_paths(node, bindings=None):
    """Expand constant filename loops so each declared upload is checked."""
    bindings = bindings or {}
    if (isinstance(node, ast.For) and isinstance(node.target, ast.Name)
            and isinstance(node.iter, (ast.Tuple, ast.List))
            and all(isinstance(item, ast.Constant) and isinstance(item.value, str)
                    for item in node.iter.elts)):
        for item in node.iter.elts:
            for statement in node.body:
                yield from image_upload_paths(statement, {**bindings, node.target.id: item.value})
        for statement in node.orelse:
            yield from image_upload_paths(statement, bindings)
        return
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"add_local_file", "add_local_dir"}):
        yield Path(local_upload_path(node.args[0], bindings))
    for child in ast.iter_child_nodes(node):
        yield from image_upload_paths(child, bindings)


def test_every_modal_image_upload_source_exists():
    """A source move must not leave an image uploading an old root filename."""
    checked = 0
    for source in (ROOT / "scripts").rglob("modal_*.py"):
        for path in image_upload_paths(ast.parse(source.read_text())):
            assert path.exists(), f"{source}: missing Modal upload source {path}"
            checked += 1
    assert checked > 20


def test_image_upload_checks_expand_all_static_loop_members():
    tree = ast.parse('''
for filename in ('first.py', 'second.py'):
    image = image.add_local_file(ROOT / 'scripts/training' / filename, '/app/' + filename)
''')
    assert list(image_upload_paths(tree)) == [ROOT / 'scripts/training/first.py',
                                            ROOT / 'scripts/training/second.py']


@pytest.mark.parametrize("relative", [
    "scripts/evaluation/quick_dev_eval.py",
    "scripts/evaluation/local_moonshine_track2_latency.py",
    "scripts/training/finetune_parakeet.py",
])
def test_local_cli_help_from_another_working_directory(tmp_path, relative):
    """Direct entrypoints must find shared helpers without relying on the cwd."""
    result = subprocess.run([sys.executable, str(ROOT / relative), "--help"],
                            cwd=tmp_path, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_flat_remote_helpers_import_without_local_bootstrap(tmp_path):
    """Uploaded helpers must still work when their paths resemble /app/file.py."""
    for relative in (
        "scripts/evaluation/quick_dev_eval.py",
        "scripts/training/finetune_parakeet.py",
        "scripts/data/modal_training_data.py",
        "scripts/training/qwen_training_controls.py",
    ):
        shutil.copy2(ROOT / relative, tmp_path / Path(relative).name)
    environment = dict(os.environ)
    environment.pop("SAPC_TRAIN_ROOT", None)
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import quick_dev_eval, finetune_parakeet, modal_training_data, qwen_training_controls
expected = Path(sys.argv[1])
assert quick_dev_eval.ROOT == expected
assert finetune_parakeet.ROOT == expected
assert modal_training_data.manifest_speakers
assert qwen_training_controls.latest_complete_checkpoint
"""
    result = subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path)],
                            cwd=tmp_path, env=environment, text=True,
                            capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_migration_destinations_and_packaging_defaults():
    """The documented moves and packager source directories must agree."""
    mapping = json.loads((ROOT / "docs/maintenance/layout_migration.json").read_text())
    assert all((ROOT / destination).exists() for destination in mapping.values())
    from scripts.submission import package_moonshine_track2, package_merged_track1

    assert package_moonshine_track2.ROOT == ROOT
    assert package_moonshine_track2.SOURCE == ROOT / "submissions/track2/moonshine"
    assert package_merged_track1.PACKAGE == ROOT / "submissions/track1/ultra_merged"
    assert (package_moonshine_track2.SOURCE / "model.py").is_file()
    assert (package_merged_track1.PACKAGE / "setup.sh").is_file()


def test_local_modal_helpers_use_the_active_python_environment():
    """Download and watcher commands must not depend on a personal home path."""
    from scripts.data import refresh_box_modal_secret
    from scripts.submission import download_parakeet_best, finalize_modal_track1
    from scripts.monitoring import watch_qwen_training

    expected = Path(sys.executable).with_name("modal")
    for helper in (refresh_box_modal_secret, download_parakeet_best,
                   finalize_modal_track1, watch_qwen_training):
        assert helper.MODAL == expected
