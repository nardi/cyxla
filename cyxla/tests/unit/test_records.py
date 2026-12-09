"""Tests of programs in bundles, and of the executable features they rely on."""

import ctypes
import importlib.metadata
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import new_target_name, register_as

import cyxla as cx
from cyxla import _records
from cyxla._records import (
    RECORD_VERSION,
    BoundArgument,
    BoundExecutable,
    MissingTarget,
    MissingTargetError,
    TargetMismatchError,
    check_targets,
    load_program,
    missing_targets,
    pack_program,
    record_custom_calls,
)


def compiled_square() -> cx.Executable:
    """Returns the executable of `x ** 2 + 1` for three float64 values."""
    program = cx.lower(lambda x: x**2 + 1, (jax.ShapeDtypeStruct((3,), jnp.float64),))
    executable, _ = cx.compile_program(program, disk_cache=False)
    return executable


def packed(executable: cx.Executable) -> tuple[cx.Bundle, dict[str, Any]]:
    """Returns a bundle that holds an executable, and the record of it."""
    writer = cx.BundleWriter("test.program", 1)
    record = pack_program(writer, "square", executable)
    data = writer.to_bytes({"record": record})
    bundle = cx.Bundle(data, "test.program", 1)
    return bundle, bundle.meta["record"]


def test_loaded_executable_runs_like_the_original() -> None:
    """Checks that the serialized executable of this machine is used, not recompiled."""
    bundle, record = packed(compiled_square())
    executable, statistics = load_program(bundle, record)
    assert (statistics.loaded, statistics.compiled) == (1, 0)
    (result,) = executable.run([np.array([1.0, 2.0, 3.0])])
    np.testing.assert_allclose(result, [2.0, 5.0, 10.0])
    assert executable.input_types == compiled_square().input_types
    assert executable.program is not None
    assert executable.program.platform == "cpu"
    assert executable.output_bytes == (24,)


def test_loaded_executable_can_be_stored_again() -> None:
    """Checks that a loaded executable has the source that storing needs."""
    bundle, record = packed(compiled_square())
    executable, _ = load_program(bundle, record)
    again, again_record = packed(executable)
    second, _ = load_program(again, again_record)
    (result,) = second.run([np.array([0.0, 0.0, 0.0])])
    np.testing.assert_allclose(result, 1.0)


def test_record_lists_custom_calls() -> None:
    """Checks that the targets of custom calls are recorded and collected."""
    program = cx.lower(
        lambda matrix: jnp.linalg.inv(matrix),
        (jax.ShapeDtypeStruct((2, 2), jnp.float64),),
    )
    executable, _ = cx.compile_program(program, disk_cache=False)
    _, with_calls = packed(executable)
    _, without = packed(compiled_square())
    assert with_calls["custom_calls"]
    assert without["custom_calls"] == []
    assert record_custom_calls([with_calls, without]) == tuple(
        sorted(with_calls["custom_calls"])
    )
    assert record_custom_calls([without]) == ()


def test_other_target_recompiles_the_source() -> None:
    """Checks the fallback for a bundle written on another machine."""
    bundle, record = packed(compiled_square())
    record = {
        **record,
        "executables": {
            "elsewhere": record["executables"][cx.target_fingerprint().key]
        },
    }
    executable, statistics = load_program(bundle, record)
    assert (statistics.loaded, statistics.compiled) == (0, 1)
    (result,) = executable.run([np.array([1.0, 2.0, 3.0])])
    np.testing.assert_allclose(result, [2.0, 5.0, 10.0])
    with pytest.raises(TargetMismatchError, match="no executable for this machine"):
        load_program(bundle, record, on_mismatch="raise")


def test_rejected_executable_recompiles_the_source() -> None:
    """Checks that an executable the plugin cannot load falls back to the source."""
    writer = cx.BundleWriter("test.program", 1)
    record = pack_program(writer, "square", compiled_square())
    key = cx.target_fingerprint().key
    writer.blobs[record["executables"][key]] = b"not an executable"
    bundle = cx.Bundle(writer.to_bytes({}), "test.program", 1)
    executable, statistics = load_program(bundle, record)
    assert statistics.compiled == 1
    assert executable.num_outputs == 1
    with pytest.raises(TargetMismatchError, match="cannot be loaded"):
        load_program(bundle, record, on_mismatch="raise")


def test_storing_needs_the_source_program() -> None:
    """Checks the error for an executable that does not know its source."""
    executable = compiled_square()
    executable.program = None
    with pytest.raises(ValueError, match="no lowered program"):
        pack_program(cx.BundleWriter("test.program", 1), "square", executable)


def test_compile_program_records_the_source() -> None:
    """Checks that both compiling and loading from the cache set the program."""
    program = cx.lower(lambda x: x - 1, (jax.ShapeDtypeStruct((2,), jnp.float64),))
    first, first_statistics = cx.compile_program(program)
    second, second_statistics = cx.compile_program(program)
    assert first.program == program == second.program
    assert second_statistics.loaded == 1 or first_statistics.loaded == 1


def test_warm_up_runs_on_zeros() -> None:
    """Checks that an executable warms up, and that one without types cannot."""
    compiled_square().warm_up()
    bare = cx.Executable.deserialize(compiled_square().serialize())
    with pytest.raises(ValueError, match="types of the arguments are not known"):
        bare.warm_up()
    # Given arguments need no types, so the executable without them can warm up too.
    bare.warm_up([np.ones(3)])


def test_warm_up_checks_given_arguments() -> None:
    """Checks that given arguments run through the same checks as `run`."""
    executable = compiled_square()
    executable.warm_up([np.ones(3)])
    with pytest.raises(ValueError, match="takes 1 arguments"):
        executable.warm_up([np.ones(3), np.ones(3)])


def test_deserialize_takes_buffers_on_several_threads() -> None:
    """Checks that views of bytes work, that empty input fails, and that threads can load."""
    data = compiled_square().serialize()
    for buffer in (data, bytearray(data), memoryview(data)[:]):
        assert cx.Executable.deserialize(buffer).num_outputs == 1
    with pytest.raises(ValueError, match="empty"):
        cx.Executable.deserialize(b"")
    with pytest.raises(RuntimeError):
        cx.Executable.deserialize(b"garbage")
    with ThreadPoolExecutor(4) as pool:
        loaded = list(pool.map(cx.Executable.deserialize, [data] * 8))
    assert all(item.num_outputs == 1 for item in loaded)


def stored_record(name: str) -> dict[str, Any]:
    """Lowers and compiles a program that calls a registered target and returns its record."""

    def function(x: jax.Array) -> jax.Array:
        call = jax.ffi.ffi_call(name, jax.ShapeDtypeStruct(x.shape, x.dtype))
        return call(x, factor=np.float64(3.0)) + 1.0

    program = cx.lower(
        function, (jax.ShapeDtypeStruct((4,), jnp.float64),), custom_calls=[name]
    )
    executable, _ = cx.compile_program(program, disk_cache=False)
    return pack_program(cx.BundleWriter("test.program", 1), "scale", executable)


def test_record_names_the_provider_of_a_target(ffi_library: ctypes.CDLL) -> None:
    """Checks that a record holds the provider of a target with its version."""
    provided = new_target_name("provided")
    register_as("pytest", provided, ffi_library.scale_handler())
    assert stored_record(provided)["registered_targets"] == {
        provided: {
            "provider": "pytest",
            "version": importlib.metadata.version("pytest"),
        }
    }
    script = new_target_name("script")
    register_as("__main__", script, ffi_library.scale_handler())
    assert stored_record(script)["registered_targets"] == {
        script: {"provider": None, "version": None}
    }


def test_package_without_a_distribution_has_no_version(
    ffi_library: ctypes.CDLL,
) -> None:
    """Checks that a provider that no installed distribution ships has no version."""
    name = new_target_name("loose")
    register_as("loose_module", name, ffi_library.scale_handler())
    assert stored_record(name)["registered_targets"][name] == {
        "provider": "loose_module",
        "version": None,
    }


def test_targets_that_the_plugin_has_built_in_are_not_recorded() -> None:
    """Checks that only targets in the registry are recorded, and only with a platform."""
    assert _records.registered_targets([new_target_name("builtin")], "cpu") == {}
    assert _records.registered_targets([new_target_name("builtin")], None) == {}


def test_records_without_targets_need_none() -> None:
    """Checks that a record from before targets were recorded passes the check."""
    old = {"platform": "cpu", "custom_calls": ["something"]}
    assert missing_targets([old]) == ()
    check_targets([old])


def test_missing_targets_are_reported_once(ffi_library: ctypes.CDLL) -> None:
    """Checks that registered targets pass and that missing ones come back sorted."""
    known = new_target_name("known")
    register_as("pytest", known, ffi_library.scale_handler())
    absent = new_target_name("absent")
    other = new_target_name("other")
    origin = {"provider": "somewhere", "version": "1.2"}
    records = [
        {"platform": "cpu", "registered_targets": {known: origin, other: origin}},
        {"platform": "cpu", "registered_targets": {absent: origin, other: origin}},
    ]
    assert missing_targets(records) == (
        MissingTarget(absent, "somewhere", "1.2"),
        MissingTarget(other, "somewhere", "1.2"),
    )


def test_check_names_each_missing_target() -> None:
    """Checks the three forms of the error, by what is known about the provider."""
    unknown = new_target_name("unknown")
    versionless = new_target_name("versionless")
    full = new_target_name("full")
    record = {
        "platform": "cpu",
        "registered_targets": {
            unknown: {"provider": None, "version": None},
            versionless: {"provider": "loose_module", "version": None},
            full: {"provider": "library", "version": "2.0"},
        },
    }
    with pytest.raises(MissingTargetError) as caught:
        check_targets([record])
    message = str(caught.value)
    assert f"{unknown} (FFI target, the provider is not known)" in message
    assert f"{versionless} (FFI target, provided by loose_module)" in message
    assert f"{full} (FFI target, provided by library 2.0)" in message
    assert "Import the library" in message


def test_check_imports_the_provider_when_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ffi_library: ctypes.CDLL
) -> None:
    """Checks that importing the provider registers its targets, but only on request."""
    name = new_target_name("late")
    module = new_target_name("late_provider")
    (tmp_path / f"{module}.py").write_text(
        "import os\n"
        "import cyxla\n"
        'cyxla.register_ffi_target(os.environ["LATE_TARGET"], int(os.environ["LATE_HANDLER"]))\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("LATE_TARGET", name)
    monkeypatch.setenv("LATE_HANDLER", str(ffi_library.scale_handler()))
    record = {
        "platform": "cpu",
        "registered_targets": {name: {"provider": module, "version": "1.0"}},
    }
    try:
        with pytest.raises(MissingTargetError, match=f"provided by {module} 1.0"):
            check_targets([record])
        assert module not in sys.modules
        check_targets([record], import_providers=True)
        assert cx.target_provider(name) == module
        assert missing_targets([record]) == ()
    finally:
        sys.modules.pop(module, None)


def test_check_reports_a_provider_that_cannot_be_imported() -> None:
    """Checks the error for a provider that is not installed."""
    record = {
        "platform": "cpu",
        "registered_targets": {
            new_target_name("gone"): {
                "provider": "cyxla_test_not_installed",
                "version": "1",
            }
        },
    }
    with pytest.raises(MissingTargetError, match="cyxla_test_not_installed.*cannot be"):
        check_targets([record], import_providers=True)


def test_check_still_fails_when_the_import_registers_nothing() -> None:
    """Checks that importing a provider that does not register the target is not enough."""
    record = {
        "platform": "cpu",
        "registered_targets": {
            new_target_name("silent"): {"provider": "json", "version": None}
        },
    }
    with pytest.raises(MissingTargetError, match="provided by json"):
        check_targets([record], import_providers=True)


def compiled_affine() -> cx.Executable:
    """Returns the executable of `weights @ state + offset`, with two results."""

    def affine(weights: jax.Array, state: jax.Array) -> tuple[jax.Array, jax.Array]:
        product = weights.reshape(2, 3) @ state
        return product, product.sum()

    program = cx.lower(
        affine,
        (
            jax.ShapeDtypeStruct((6,), jnp.float64),
            jax.ShapeDtypeStruct((3,), jnp.float64),
        ),
    )
    executable, _ = cx.compile_program(program, disk_cache=False)
    return executable


WEIGHTS = {"layer": np.arange(6.0).reshape(2, 3)}
"""A tree of weights, which the tests flatten into the first argument of `affine`."""


def packed_affine(**options: Any) -> tuple[cx.Bundle, dict[str, Any]]:
    """Returns a bundle with the `affine` program, stored with the given options."""
    writer = cx.BundleWriter("test.program", 1)
    record = pack_program(writer, "affine", compiled_affine(), **options)
    bundle = cx.Bundle(writer.to_bytes({"record": record}), "test.program", 1)
    return bundle, bundle.meta["record"]


def test_record_has_version_and_compile_options() -> None:
    """Checks the new fields of every record."""
    bundle, record = packed(compiled_square())
    assert record["version"] == RECORD_VERSION
    assert bytes(bundle.blob(record["compile_options"])) == cx.compile_options()
    assert record["bound_arguments"] == {}
    assert "argument_names" not in record and "result_names" not in record


def test_bound_arguments_are_inserted() -> None:
    """Checks that a bound argument is stored and inserted by `run` and `run_named`."""
    fingerprint = cx.tree_fingerprint(WEIGHTS, np.shape)
    bundle, record = packed_affine(
        argument_names=["weights", "state"],
        result_names=["product", "total"],
        bound_arguments={
            "weights": BoundArgument(WEIGHTS["layer"].ravel(), fingerprint)
        },
    )
    assert record["bound_arguments"]["weights"]["index"] == 0
    loaded, _ = load_program(bundle, record, bind=True)
    assert loaded.argument_names == ("state",)
    assert loaded.result_names == ("product", "total")
    assert loaded.input_types == (cx.ArrayType(np.dtype(np.float64), (3,)),)
    assert loaded.fingerprints == {"weights": fingerprint}
    product, total = loaded.run([np.ones(3)])
    np.testing.assert_allclose(product, [3.0, 12.0])
    assert total == 15.0
    named = loaded.run_named({"state": np.ones(3)})
    np.testing.assert_allclose(named["product"], [3.0, 12.0])
    loaded.warm_up()
    loaded.warm_up([np.ones(3)])
    with pytest.raises(ValueError, match="takes 1 arguments besides the bound ones"):
        loaded.run([np.ones(6), np.ones(3)])
    with pytest.raises(ValueError, match=r"takes the arguments \['state'\]"):
        loaded.run_named({"weights": np.ones(6)})
    # Without `bind` the executable takes every argument.
    full, _ = load_program(bundle, record)
    (product, _) = full.run([np.zeros(6), np.ones(3)])
    np.testing.assert_allclose(product, 0.0)


def test_bound_argument_without_fingerprint() -> None:
    """Checks a plain array as a bound value, and a record without names."""
    bundle, record = packed_affine(
        argument_names=["weights", "state"],
        bound_arguments={"weights": np.ones(6, dtype=np.float32)},
    )
    assert record["bound_arguments"]["weights"]["fingerprint"] is None
    loaded, _ = load_program(bundle, record, bind=True)
    assert loaded.fingerprints == {}
    assert loaded.result_names is None
    with pytest.raises(ValueError, match="no names"):
        loaded.run_named({"state": np.ones(3)})
    unnamed_bundle, unnamed = packed(compiled_square())
    plain, _ = load_program(unnamed_bundle, unnamed, bind=True)
    assert plain.argument_names is None
    (result,) = plain.run([np.zeros(3)])
    np.testing.assert_allclose(result, 1.0)


def test_names_and_bound_arguments_are_checked() -> None:
    """Checks the errors for names and bound values that do not fit the program."""
    with pytest.raises(ValueError, match="has 2 arguments, but 1 names"):
        packed_affine(argument_names=["weights"])
    with pytest.raises(ValueError, match="not unique"):
        packed_affine(result_names=["value", "value"])
    with pytest.raises(ValueError, match="not one of the `argument_names`"):
        packed_affine(bound_arguments={"weights": np.ones(6)})
    with pytest.raises(ValueError, match="has 5 elements"):
        packed_affine(
            argument_names=["weights", "state"],
            bound_arguments={"weights": np.ones(5)},
        )


def test_newer_record_is_refused() -> None:
    """Checks that a record of a newer format version does not load."""
    bundle, record = packed(compiled_square())
    with pytest.raises(ValueError, match="reads records up to version"):
        load_program(bundle, {**record, "version": RECORD_VERSION + 1})
    # A record without a version is a record of version 1.
    older = {key: value for key, value in record.items() if key != "version"}
    executable, _ = load_program(bundle, older)
    assert executable.num_outputs == 1


def test_bound_executable_needs_argument_types() -> None:
    """Checks the error for an executable whose argument types are not known."""
    bare = cx.Executable.deserialize(compiled_square().serialize())
    with pytest.raises(ValueError, match="are not known"):
        BoundExecutable(bare, {})
