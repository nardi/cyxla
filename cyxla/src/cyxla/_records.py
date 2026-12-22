"""Programs in bundles: the StableHLO of a program with the executables that were compiled from it.

A record keeps the StableHLO bytecode of a program, which any machine with the right plugin
can compile, and the serialized executable for each target that has one. Loading uses the
executable of the current target when there is one and compiles the bytecode otherwise.
A record can also contain names for the arguments and results, and the values of bound
arguments. `docs/record-format.md` specifies the fields, so that readers without Python
can load the programs.
"""

import importlib
import importlib.metadata
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple, overload

import numpy as np
from numpy.typing import ArrayLike

from cyxla import _ffi, _native_functions, _targets
from cyxla._arguments import as_input, zero_arguments
from cyxla._bundle import Bundle, BundleWriter
from cyxla._cache import CompileStatistics, compile_options, compile_program
from cyxla._lowering import LoweredProgram
from cyxla._runtime import CODES, Executable
from cyxla._trees import LeafInfo, decode_fingerprint, encode_fingerprint
from cyxla._types import ArrayType, refuse_callbacks

__all__ = [
    "BoundArgument",
    "BoundExecutable",
    "check_targets",
    "load_program",
    "missing_targets",
    "MissingTarget",
    "MissingTargetError",
    "pack_program",
    "record_custom_calls",
    "RECORD_VERSION",
    "TargetMismatchError",
]

RECORD_VERSION = 2
"""The version of the record format that `pack_program` writes.

A record without a `version` field has version 1. `load_program` reads every version up to
this one.
"""


class TargetMismatchError(RuntimeError):
    """A bundle has no executable that this machine can load, and recompiling is off."""


class MissingTargetError(RuntimeError):
    """A program calls an FFI target that no library has registered in this process."""


class MissingTarget(NamedTuple):
    """An FFI target or native function that a stored program needs and this process lacks."""

    name: str
    """The name of the custom call target."""
    provider: str | None
    """The package that registered the target when the program was stored, if known."""
    version: str | None
    """The version of the distribution of the provider at that time, if known."""
    kind: str = "FFI target"
    """Either `FFI target` or `native function`."""


def distribution_version(package: str | None) -> str | None:
    """Returns the version of the distribution that provides a top-level package, if any."""
    if package is None:
        return None
    for distribution in importlib.metadata.packages_distributions().get(package, ()):
        return importlib.metadata.version(distribution)
    return None


def registered_targets(
    names: Sequence[str], platform: str | None
) -> dict[str, dict[str, str | None]]:
    """Returns the provider and its version for each target that was registered with cyxla.

    A target that the plugin has built in is not in the registry. Nothing has to register it
    when a program loads, so it is left out.
    """
    if platform is None:
        return {}
    found: dict[str, dict[str, str | None]] = {}
    for name in names:
        # Native functions are recorded by their own names, which tell more than the target
        # of the handler that calls them.
        if name == _targets.NATIVE_TARGET:
            continue
        target = _ffi.targets.get((_ffi.platform_key(platform), name))
        if target is not None:
            found[name] = {
                "provider": target.provider,
                "version": distribution_version(target.provider),
            }
    return found


def native_function_origins(text: str) -> dict[str, dict[str, str | None]]:
    """Returns the provider and its version for each native function that a module calls."""
    found: dict[str, dict[str, str | None]] = {}
    for name in _targets.native_function_names(text):
        info = _native_functions.native_functions.get(name)
        provider = None if info is None else info.provider
        found[name] = {"provider": provider, "version": distribution_version(provider)}
    return found


class BoundArgument(NamedTuple):
    """The value of a bound argument, with the fingerprint of the tree that it is flattened from."""

    value: ArrayLike
    """The flat array that the program takes for the argument."""
    fingerprint: Sequence[LeafInfo] | None = None
    """The `tree_fingerprint` of the tree, or `None` when the argument is not a tree."""


def check_names(
    names: Sequence[str] | None, count: int, subject: str
) -> list[str] | None:
    """Returns a list of names after a check that there is one unique name per item."""
    if names is None:
        return None
    listed = list(names)
    if len(listed) != count:
        raise ValueError(
            f"The program has {count} {subject}, but {len(listed)} names were given."
        )
    if len(set(listed)) != len(listed):
        raise ValueError(f"The names of the {subject} are not unique: {listed}.")
    return listed


def pack_program(
    writer: BundleWriter,
    name: str,
    executable: Executable,
    *,
    argument_names: Sequence[str] | None = None,
    result_names: Sequence[str] | None = None,
    bound_arguments: Mapping[str, ArrayLike | BoundArgument] | None = None,
) -> dict[str, Any]:
    """Adds an executable and its source to a bundle and returns the record for the header.

    The executable has to come from `compile_program` or `load_program`, so that its
    StableHLO is known. The record goes into the header of the bundle, and `load_program`
    reads it from there. The serialized compile options are stored as well, because a
    reader without JAX cannot create them.

    `argument_names` and `result_names` give a unique name to each flat argument and
    each flat result. `bound_arguments` stores the values of some arguments, by name, so
    it needs `argument_names`. Each value is converted to the type of its argument, as
    in `Executable.run`. A `BoundArgument` also stores the fingerprint of the tree that
    the value is flattened from. A bound argument is still an input of the program, so
    new values with the same shape do not need a new executable.
    """
    program = executable.program
    if program is None or executable.input_types is None:
        raise ValueError(
            "The executable has no lowered program, so it cannot be stored."
        )
    refuse_callbacks(program, "stored")
    code_blob = f"{name}.code"
    executable_blob = f"{name}.executable"
    options_blob = f"{name}.compile_options"
    input_types = executable.input_types
    arguments = check_names(argument_names, len(input_types), "arguments")
    results = check_names(result_names, executable.num_outputs, "results")
    bound: dict[str, Any] = {}
    for argument, value in (bound_arguments or {}).items():
        if arguments is None or argument not in arguments:
            raise ValueError(
                f"The bound argument {argument} is not one of the `argument_names`."
            )
        index = arguments.index(argument)
        fingerprint = None
        if isinstance(value, BoundArgument):
            value, fingerprint = value
        array = as_input(value, input_types[index], index, CODES)
        blob = f"{name}.argument.{argument}"
        writer.add(blob, array)
        bound[argument] = {
            "index": index,
            "blob": blob,
            "fingerprint": None
            if fingerprint is None
            else encode_fingerprint(fingerprint),
        }
    writer.add(code_blob, program.code)
    writer.add(executable_blob, executable.serialize())
    writer.add(options_blob, compile_options())
    custom_calls = _targets.custom_call_targets(program.text)
    record: dict[str, Any] = {
        "version": RECORD_VERSION,
        "name": name,
        "platform": program.platform,
        "input_types": [
            [item.dtype.name, list(item.shape)] for item in executable.input_types
        ],
        "custom_calls": list(custom_calls),
        "registered_targets": registered_targets(custom_calls, program.platform),
        "native_functions": native_function_origins(program.text),
        "code": code_blob,
        "executables": {_targets.target_fingerprint().key: executable_blob},
        "compile_options": options_blob,
        "bound_arguments": bound,
    }
    if arguments is not None:
        record["argument_names"] = arguments
    if results is not None:
        record["result_names"] = results
    return record


def record_custom_calls(records: list[Mapping[str, Any]]) -> tuple[str, ...]:
    """Returns the custom call targets that any of the records needs, sorted.

    A process registers their handlers before it loads the programs.
    """
    return tuple(
        sorted({target for record in records for target in record["custom_calls"]})
    )


def missing_targets(records: Sequence[Mapping[str, Any]]) -> tuple[MissingTarget, ...]:
    """Returns the targets and native functions that records need which are not registered.

    Only targets that were registered with cyxla when the program was stored count, since
    the plugin has the others built in. Every native function that a program calls counts.
    Call it after `initialize`, which registers the handlers of jaxlib, and after the
    libraries of the programs are imported. A record that an older version of cyxla wrote
    has none of them and needs none.
    """
    found: dict[tuple[str, str], MissingTarget] = {}
    for record in records:
        platform = _ffi.platform_key(record["platform"])
        for name, origin in record.get("registered_targets", {}).items():
            if (platform, name) not in _ffi.applied:
                found.setdefault(
                    ("FFI target", name),
                    MissingTarget(name, origin["provider"], origin["version"]),
                )
        for name, origin in record.get("native_functions", {}).items():
            if name not in _native_functions.native_functions:
                found.setdefault(
                    ("native function", name),
                    MissingTarget(
                        name, origin["provider"], origin["version"], "native function"
                    ),
                )
    return tuple(sorted(found.values(), key=lambda target: (target.kind, target.name)))


def check_targets(
    records: Sequence[Mapping[str, Any]], import_providers: bool = False
) -> None:
    """Raises a `MissingTargetError` unless the targets and functions of records are registered.

    The error names each one with the package and version that provided it. With
    `import_providers` the missing ones are imported first, which makes the library register
    its handlers. A name in a file is code to run, so this stays off unless the caller
    trusts the file. For a handler that is too new for the plugin, the error names the
    version of the plugin and the version that the handler needs.
    """
    missing = missing_targets(records)
    if missing and import_providers:
        for package in sorted(
            {target.provider for target in missing if target.provider}
        ):
            try:
                importlib.import_module(package)
            except ImportError as error:
                raise MissingTargetError(
                    f"The package {package}, which provides FFI targets, cannot be "
                    f"imported: {error}"
                ) from error
        missing = missing_targets(records)
    if not missing:
        return
    lines = [
        "The programs need FFI targets or native functions that are not registered:"
    ]
    for target in missing:
        match target.provider, target.version:
            case None, _:
                origin = "the provider is not known"
            case provider, None:
                origin = f"provided by {provider}"
            case _:
                origin = f"provided by {target.provider} {target.version}"
        lines.append(f"  {target.name} ({target.kind}, {origin})")
    refusals = [
        refusal
        for target in missing
        if (refusal := _ffi.explain_refusal(target.name)) is not None
    ]
    if len(refusals) < len(missing):
        lines.append(
            "Import the library that provides them before loading the programs."
        )
    lines.extend(refusals)
    raise MissingTargetError("\n".join(lines))


class BoundExecutable:
    """An executable with stored values for some of its arguments.

    `run` takes the other arguments in their order and inserts the stored values at their
    positions. `load_program` returns one with `bind=True`.
    """

    def __init__(
        self,
        executable: Executable,
        bound_arguments: Mapping[int, np.ndarray],
        argument_names: Sequence[str] | None = None,
        result_names: Sequence[str] | None = None,
        fingerprints: Mapping[str, tuple[LeafInfo, ...]] | None = None,
    ) -> None:
        if executable.input_types is None:
            raise ValueError(
                "The types of the arguments of the executable are not known."
            )
        self.executable = executable
        """The executable, which takes all arguments."""
        self.bound_arguments = dict(bound_arguments)
        """The stored values by the position of their argument."""
        self.all_argument_names = (
            None if argument_names is None else tuple(argument_names)
        )
        """The names of all arguments, or `None` when the record has no names."""
        self.result_names = None if result_names is None else tuple(result_names)
        """The names of the results, or `None` when the record has no names."""
        self.fingerprints = dict(fingerprints or {})
        """The tree fingerprints of the bound arguments that have one, by name."""

    @property
    def free_positions(self) -> tuple[int, ...]:
        """The positions of the arguments that `run` takes, among all arguments."""
        assert self.executable.input_types is not None
        count = len(self.executable.input_types)
        return tuple(
            index for index in range(count) if index not in self.bound_arguments
        )

    @property
    def argument_names(self) -> tuple[str, ...] | None:
        """The names of the arguments that `run` takes, or `None` without names."""
        if self.all_argument_names is None:
            return None
        return tuple(self.all_argument_names[index] for index in self.free_positions)

    @property
    def input_types(self) -> tuple[ArrayType, ...]:
        """The types of the arguments that `run` takes."""
        types = self.executable.input_types
        assert types is not None
        return tuple(types[index] for index in self.free_positions)

    def merge_arguments(self, arguments: Sequence[ArrayLike]) -> list[ArrayLike]:
        """Returns the arguments of the executable, with the stored values inserted."""
        positions = self.free_positions
        if len(arguments) != len(positions):
            raise ValueError(
                f"The program takes {len(positions)} arguments besides the bound ones, "
                f"not {len(arguments)}."
            )
        merged: dict[int, ArrayLike] = dict(self.bound_arguments)
        merged.update(zip(positions, arguments, strict=True))
        return [merged[index] for index in range(len(merged))]

    def run(
        self, arguments: Sequence[ArrayLike], zero_copy: bool = True
    ) -> list[np.ndarray]:
        """Executes the program on the arguments that are not bound, as `Executable.run`."""
        return self.executable.run(self.merge_arguments(arguments), zero_copy)

    def run_named(self, arguments: Mapping[str, ArrayLike]) -> dict[str, np.ndarray]:
        """Executes the program on named arguments and returns the results by name.

        The record has to contain `argument_names` and `result_names`.
        """
        names = self.argument_names
        if names is None or self.result_names is None:
            raise ValueError("The record has no names for the arguments and results.")
        if set(arguments) != set(names):
            raise ValueError(
                f"The program takes the arguments {list(names)}, not {list(arguments)}."
            )
        results = self.run([arguments[name] for name in names])
        return dict(zip(self.result_names, results, strict=True))

    def warm_up(self, arguments: Sequence[ArrayLike] | None = None) -> None:
        """Executes the program once, on zeros unless arguments are given."""
        if arguments is None:
            arguments = zero_arguments(self.input_types)
        self.executable.warm_up(self.merge_arguments(arguments))


def bind_record_arguments(
    bundle: Bundle, record: Mapping[str, Any], executable: Executable
) -> BoundExecutable:
    """Returns the executable with the bound arguments and the names of a record."""
    assert executable.input_types is not None
    bound: dict[int, np.ndarray] = {}
    fingerprints: dict[str, tuple[LeafInfo, ...]] = {}
    for argument, entry in record.get("bound_arguments", {}).items():
        expected = executable.input_types[entry["index"]]
        bound[entry["index"]] = bundle.array(entry["blob"], expected.dtype).reshape(
            expected.shape
        )
        if entry["fingerprint"] is not None:
            fingerprints[argument] = decode_fingerprint(entry["fingerprint"])
    return BoundExecutable(
        executable,
        bound,
        record.get("argument_names"),
        record.get("result_names"),
        fingerprints,
    )


@overload
def load_program(
    bundle: Bundle,
    record: Mapping[str, Any],
    on_mismatch: Literal["recompile", "raise"] = "recompile",
    *,
    bind: Literal[False] = False,
) -> tuple[Executable, CompileStatistics]: ...


@overload
def load_program(
    bundle: Bundle,
    record: Mapping[str, Any],
    on_mismatch: Literal["recompile", "raise"] = "recompile",
    *,
    bind: Literal[True],
) -> tuple[BoundExecutable, CompileStatistics]: ...


def load_program(
    bundle: Bundle,
    record: Mapping[str, Any],
    on_mismatch: Literal["recompile", "raise"] = "recompile",
    *,
    bind: bool = False,
) -> tuple[Executable | BoundExecutable, CompileStatistics]:
    """Loads the executable of a record, and returns it with the cost of loading it.

    The executable of the current target is deserialized. If the record has none, or the
    plugin rejects it, the StableHLO is compiled instead, unless `on_mismatch` is `raise`.
    The executable has its argument types and its `program` set, as if it came from
    `compile_program`, and it takes all arguments. With `bind=True` the result is a
    `BoundExecutable` that contains the bound arguments and the names of the record.
    """
    version = record.get("version", 1)
    if version > RECORD_VERSION:
        raise ValueError(
            f"The record of {record['name']} has version {version}, but this version of "
            f"cyxla reads records up to version {RECORD_VERSION}."
        )
    executable, statistics = load_executable(bundle, record, on_mismatch)
    if bind:
        return bind_record_arguments(bundle, record, executable), statistics
    return executable, statistics


def load_executable(
    bundle: Bundle,
    record: Mapping[str, Any],
    on_mismatch: Literal["recompile", "raise"],
) -> tuple[Executable, CompileStatistics]:
    """Deserializes or compiles the executable of a record, as `load_program` describes."""
    input_types = tuple(
        ArrayType(np.dtype(dtype), tuple(shape))
        for dtype, shape in record["input_types"]
    )
    blob = record["executables"].get(_targets.target_fingerprint().key)
    if blob is not None:
        start = time.perf_counter()
        try:
            executable = Executable.deserialize(bundle.blob(blob))
        except RuntimeError as error:
            failure = str(error)
        else:
            executable.input_types = input_types
            executable.program = LoweredProgram(
                bytes(bundle.blob(record["code"])), "", input_types, record["platform"]
            )
            return executable, CompileStatistics(
                load_seconds=time.perf_counter() - start, loaded=1
            )
    else:
        failure = "the bundle has no executable for this machine"
    if on_mismatch == "raise":
        raise TargetMismatchError(
            f"The program {record['name']} cannot be loaded: {failure}."
        )
    program = LoweredProgram(
        bytes(bundle.blob(record["code"])), "", input_types, record["platform"]
    )
    return compile_program(program, disk_cache=False)
