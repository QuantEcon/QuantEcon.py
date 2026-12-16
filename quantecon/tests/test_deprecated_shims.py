"""
Tests for the deprecated top-level shim modules (``quantecon.lss`` etc.)

"""
import importlib
import pkgutil

import pytest

import quantecon as qe


# `matrix_eqn` is checked in test_matrix_eqn.py
EXCLUDED = {'matrix_eqn'}


def _shim_names():
    # A shim `quantecon/<name>.py` forwards to `quantecon/_<name>.py`
    modules = {info.name for info in pkgutil.iter_modules(qe.__path__)}
    return sorted(
        name for name in modules
        if '_' + name in modules and name not in EXCLUDED
    )


SHIMS = _shim_names()


def test_shims_are_found():
    assert 'lss' in SHIMS
    assert 'quad' not in SHIMS


@pytest.mark.parametrize('shim_name', SHIMS)
def test_shim_names_are_exported_by_quantecon(shim_name):
    # Each shim tells users to import its names from the `quantecon`
    # namespace, and the API docs document them there, so every name a
    # shim lists has to be available from `quantecon`.
    shim = importlib.import_module('quantecon.' + shim_name)
    private = importlib.import_module('quantecon._' + shim_name)
    for name in shim.__all__:
        assert getattr(qe, name) is getattr(private, name)
