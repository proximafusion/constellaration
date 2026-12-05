import builtins
import importlib
import logging
from functools import partial

import version


def _no_about(real_import, name, *args, **kwargs):
    if name == "constellaration.__about__":
        raise ImportError(name)
    return real_import(name, *args, **kwargs)


def test_unknown_version_logs_warning(monkeypatch, caplog):
    monkeypatch.setattr(builtins, "__import__", partial(_no_about, builtins.__import__))
    with caplog.at_level(logging.WARNING):
        importlib.reload(version)
    monkeypatch.undo()
    importlib.reload(version)
    assert "unknown" in caplog.text
