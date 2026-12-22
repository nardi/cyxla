"""Tests of the records that the extension module and the Python layer share."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cyxla._types import (
    ArrayType,
    ErrorInfo,
    OptionValue,
    Plugin,
    RuntimeInfo,
    refuse_callbacks,
)


def test_array_type_has_the_size_of_the_array() -> None:
    """Checks the number of elements and bytes, also for a scalar and an empty array."""
    matrix = ArrayType(np.dtype(np.float32), (2, 3))
    assert (matrix.size, matrix.nbytes) == (6, 24)
    scalar = ArrayType(np.dtype(np.float64), ())
    assert (scalar.size, scalar.nbytes) == (1, 8)
    assert ArrayType(np.dtype(np.float64), (0, 3)).nbytes == 0


def test_plugin_defaults() -> None:
    """Checks that a plugin needs no options and no libraries to load first."""
    plugin = Plugin(platform="cpu", path=Path("libpjrt.so"), source="test")
    assert plugin.create_options == {}
    assert plugin.preload == ()
    options: dict[str, OptionValue] = {"cpu_device_count": 1}
    assert plugin._replace(create_options=options).create_options == options


def test_runtime_records_have_named_fields() -> None:
    """Checks the fields that `runtime_info` and `error_info` fill."""
    info = RuntimeInfo(
        api_major_version=0,
        api_minor_version=111,
        platform="cpu",
        aliased_inputs=True,
        inplace_outputs=True,
    )
    assert info.platform == "cpu"
    assert ErrorInfo(count=0, last_message="") == (0, "")


def test_programs_with_callbacks_are_refused() -> None:
    """Checks that the error names the refused action, and that other programs pass."""
    refuse_callbacks(SimpleNamespace(callbacks=None), "stored")
    with pytest.raises(ValueError, match="cannot be stored"):
        refuse_callbacks(SimpleNamespace(callbacks=object()), "stored")
