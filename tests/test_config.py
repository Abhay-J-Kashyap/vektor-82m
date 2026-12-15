import pytest

from embedder.cli import main
from embedder.config import apply_overrides, load_config


def test_extends_deep_merges(tmp_path):
    (tmp_path / "base.yaml").write_text("a: {x: 1, y: 2}\nb: 3\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\na: {y: 5}\n")
    assert load_config(tmp_path / "child.yaml") == {"a": {"x": 1, "y": 5}, "b": 3}


def test_set_overrides():
    assert apply_overrides({"a": {"x": 1}}, ["a.x=5", "b=[1, 2]"]) == {"a": {"x": 5}, "b": [1, 2]}


def test_cli_lists_subcommands(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for s in ["prepare-data", "pretrain", "export", "contrastive", "evaluate", "memory-eval", "release"]:
        assert s in out
