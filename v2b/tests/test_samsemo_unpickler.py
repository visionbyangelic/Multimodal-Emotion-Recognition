"""Restricted unpickler tests for the SAMSEMO check.

The SAMSEMO pickle is loaded through a restricted unpickler that
only allows pure data constructors. I built that allowlist from a
static opcode scan of the hash-verified file, after the first run
stopped on torch._utils._rebuild_tensor_v2 missing from the list.
These tests pin both directions: a small torch-saved dict of
tensors loads fine, and pickles naming executable globals are
refused before anything runs.
"""

import collections
import importlib.util
import io
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

_spec = importlib.util.spec_from_file_location(
    "evaluate_samsemo",
    os.path.join(os.path.dirname(__file__), "..", "scripts",
                 "evaluate_samsemo.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
RestrictedUnpickler = _module.RestrictedUnpickler


def _load(blob):
    return RestrictedUnpickler(io.BytesIO(blob)).load()


def test_torch_tensor_dict_loads():
    original = collections.OrderedDict([
        ("text", torch.tensor([[1.0, 2.0], [3.0, 4.0]])),
        ("labels", [1, 0, 1]),
        ("nested", {"spec_lens": (3, 5)}),
    ])
    loaded = _load(pickle.dumps(original))
    assert list(loaded.keys()) == ["text", "labels", "nested"]
    assert torch.equal(loaded["text"], original["text"])
    assert loaded["labels"] == [1, 0, 1]
    assert loaded["nested"]["spec_lens"] == (3, 5)


def test_executable_globals_refused():
    # Hand-written pickle streams naming executable globals. The
    # unpickler must refuse at find_class, before any call happens.
    for blob in [
            b"cos\nsystem\n(S'echo should-not-run'\ntR.",
            b"csubprocess\nPopen\n((S'echo'\nltR.",
            b"cbuiltins\neval\n(S'1+1'\ntR.",
            b"cbuiltins\nexec\n(S'pass'\ntR.",
    ]:
        try:
            _load(blob)
        except pickle.UnpicklingError:
            continue
        raise AssertionError(
            "restricted unpickler accepted %r" % blob[:30])


if __name__ == "__main__":
    test_torch_tensor_dict_loads()
    test_executable_globals_refused()
    print("test_samsemo_unpickler: PASS")
