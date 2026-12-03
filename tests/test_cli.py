import importlib

import pytest

from fep_kf import cli


@pytest.mark.parametrize("name", sorted(cli._ALL))
def test_every_command_module_has_main(name):
    module = importlib.import_module(cli._ALL[name].module)
    assert callable(module.main)


def test_help_lists_all_commands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = capsys.readouterr().out
    for name in cli._ALL:
        assert name in text


def test_unknown_command_fails():
    with pytest.raises(SystemExit):
        cli.main(["not-a-command"])
