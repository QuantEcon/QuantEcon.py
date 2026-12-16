"""
Tests for the deprecated top-level shim modules (``quantecon.lss`` etc.)

"""
import importlib
import pkgutil

import pytest

import quantecon as qe


# (shim, name) pairs a shim lists but `quantecon` deliberately does not
# export. `annotate_nodes` is an internal decorator for `DiGraph`, so it is not
# made public; it stays reachable through the deprecated shim until the shims
# themselves are removed.
NOT_EXPORTED = {('graph_tools', 'annotate_nodes')}


def _shim_names():
    # A shim `quantecon/<name>.py` forwards to `quantecon/_<name>.py`
    modules = {info.name for info in pkgutil.iter_modules(qe.__path__)}
    return sorted(
        name for name in modules
        if '_' + name in modules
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
        if (shim_name, name) in NOT_EXPORTED:
            continue
        assert getattr(qe, name) is getattr(private, name)


@pytest.mark.parametrize('shim_name, name', sorted(NOT_EXPORTED))
def test_not_exported_names_stay_reachable_through_shim(shim_name, name):
    shim = importlib.import_module('quantecon.' + shim_name)
    private = importlib.import_module('quantecon._' + shim_name)
    with pytest.warns(DeprecationWarning):
        assert getattr(shim, name) is getattr(private, name)
