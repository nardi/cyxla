"""Tests of the names that cyxla reads from the plugin package."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

import cyxla_pjrt_cpu  # noqa: E402
from cyxla_pjrt_cpu import CREATE_OPTIONS, PLATFORM, library_path  # noqa: E402


def test_client_is_synchronous_with_one_device() -> None:
    """Checks the platform and the options that the client is created with."""
    assert PLATFORM == "cpu"
    assert CREATE_OPTIONS == {"asynchronous": False, "cpu_device_count": 1}


@pytest.mark.parametrize(
    ("system", "name"),
    [
        ("linux", "libpjrt_cpu.so"),
        ("darwin", "libpjrt_cpu.dylib"),
        ("win32", "pjrt_cpu.dll"),
    ],
)
def test_library_has_the_name_of_the_system(
    monkeypatch: pytest.MonkeyPatch, system: str, name: str
) -> None:
    """Checks that the library is in the package, under the name for each system."""
    monkeypatch.setattr(sys, "platform", system)
    assert library_path() == Path(cyxla_pjrt_cpu.__file__).parent / name
