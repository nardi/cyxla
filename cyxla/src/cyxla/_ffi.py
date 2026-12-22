"""FFI handlers, which are the native functions that custom calls in programs run.

A program contains a custom call when a JAX primitive lowers to one. The linear algebra of
`jnp.linalg` does on the CPU, where its LAPACK kernels ship in jaxlib, and third-party
libraries add their own through `jax.ffi`. A PJRT plugin is a separate build of XLA that does
not know any of them, so each handler has to be registered with the plugin by name before a
program compiles. The plugin accepts typed FFI handlers only, and only their `execute` stage.

The metadata of a handler contains the version of the XLA FFI API that it was compiled with.
XLA refuses a handler that is newer than itself, but the plugin does not return this error.
The module therefore compares the versions before it registers a handler.
"""

import contextlib
import ctypes
import importlib
import importlib.metadata
import os
import sys
import warnings
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from cyxla import _native, _runtime

__all__ = [
    "explain_refusal",
    "mirror_by_default",
    "MIRROR_ENVIRONMENT_VARIABLE",
    "mirror_jax_registrations",
    "register_ffi_target",
    "register_jax_targets",
    "target_provider",
]


COMMAND_BUFFER_COMPATIBLE = 1
"""Handler trait that allows capturing the handler into a GPU command buffer."""

MIRROR_ENVIRONMENT_VARIABLE = "CYXLA_MIRROR_JAX"
"""Environment variable that turns the mirror of JAX's registrations off when it is `0`."""

JAXLIB_MODULES = (
    "jaxlib.lapack",
    "jaxlib.cpu_sparse",
    "jaxlib.gpu_solver",
    "jaxlib.gpu_sparse",
    "jaxlib.gpu_linalg",
    "jaxlib.gpu_prng",
)
"""Modules of jaxlib whose `registrations` function lists the handlers that JAX registers."""

PLATFORM_ALIASES = {"host": "cpu", "gpu": "cuda"}
"""Platform names of XLA that map to the names of the plugins."""

PLATFORM_REGISTRY_NAMES = {"cpu": "cpu", "cuda": "CUDA", "rocm": "ROCM"}
"""The platform names that the FFI registry of XLA takes, by lower-case platform name."""

PYTHON_CALLBACK_TARGETS = frozenset(
    {
        "xla_ffi_python_cpu_callback",
        "xla_ffi_partitioned_python_cpu_callback",
        "xla_buffer_python_cpu_callback",
    }
)
"""Handlers of jaxlib that call back into Python, which the plugin cannot run.

They read the callbacks of an executable from the execution context, and only the client
of jaxlib puts them there. Under the PJRT C API of cyxla the context is empty, and calling
the handler crashes the process. Leaving them unregistered turns that into an error at
compile time.
"""

VERSION_PROBE_TARGET = "cyxla_version_probe"
"""Target name with which `read_plugin_version` registers a handler. No program calls it."""

PASSTHROUGH_PACKAGES = frozenset({"jax", "jaxlib", "cyxla", "importlib", "builtins"})
"""Top-level packages whose frames are skipped when looking for the registering library.

A library that provides FFI handlers calls `register_ffi_target` of JAX or of cyxla, so the
frames of these packages lie between the call of the library and the registry.
"""


class Target(NamedTuple):
    """A handler registered under a name for a platform."""

    name: str
    """Name that the custom call in the program refers to."""
    handler: int
    """Address of the `XLA_FFI_Handler`."""
    platform: str
    """Lower-case platform name, as in `RuntimeInfo.platform`."""
    traits: int
    """Handler traits as a bit set."""
    provider: str | None = None
    """The top-level package that registered the handler, or `None` when it is not known."""


targets: dict[tuple[str, str], Target] = {}
"""Every registered target by platform and name, including those waiting for a plugin."""

applied: set[tuple[str, str]] = set()
"""Keys of the targets that the loaded plugin knows."""

refused: dict[str, tuple[int, int]] = {}
"""The FFI API versions of the handlers that are too new for the loaded plugin, by name."""

plugin_name: str = ""
"""The source and the version of the loaded plugin, which `load_plugin` sets for messages."""

plugin_version: tuple[int, int] | None = None
"""The major and minor FFI API version of the loaded plugin, or `None` when not known."""

jax_registration: Callable[..., None] | None = None
"""The registration function of jaxlib that `mirror_jax_registrations` replaced."""


def platform_key(platform: str) -> str:
    """Returns the lower-case name that identifies a platform, whatever its letter case."""
    name = platform.lower()
    return PLATFORM_ALIASES.get(name, name)


def calling_package() -> str | None:
    """Returns the top-level package of the nearest caller that is not part of the plumbing.

    A library registers its handlers when it is imported, through `jax.ffi` or through
    `register_ffi_target`, and both pass through frames of JAX and cyxla. The first frame
    beyond them belongs to the library. A registration from a script has no package to name.
    """
    frame = sys._getframe(1)
    while frame is not None:
        package = str(frame.f_globals.get("__name__", "")).partition(".")[0]
        if package and package not in PASSTHROUGH_PACKAGES:
            return None if package == "__main__" else package
        frame = frame.f_back
    return None


def capsule_address(capsule: object) -> int:
    """Returns the pointer inside a `PyCapsule`, whatever the name of the capsule is."""
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype = ctypes.c_char_p
    get_name.argtypes = [ctypes.py_object]
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return get_pointer(capsule, get_name(capsule)) or 0


def handler_address(handler: Any) -> int:
    """Returns the address of the `XLA_FFI_Handler` that a registration refers to.

    `handler` may be the address as an `int`, a `PyCapsule` that holds it, or a mapping of
    stage names to either, as `jax.ffi.register_ffi_target` takes. The plugin runs only the
    `execute` stage, so a handler with other stages is refused. The argument is typed `Any`
    because those forms have no common type.
    """
    match handler:
        case int():
            address = handler
        case {"execute": execute, **stages}:
            used = sorted(stage for stage, value in stages.items() if value is not None)
            if used:
                raise ValueError(
                    f"The PJRT plugin runs only the execute stage of a handler, "
                    f"not {', '.join(used)}."
                )
            return handler_address(execute)
        case Mapping():
            raise ValueError("A handler with stages needs an execute stage.")
        case _ if type(handler).__name__ == "PyCapsule":
            address = capsule_address(handler)
        case _:
            raise TypeError(
                "A handler is an address, a PyCapsule or a mapping with an execute stage, "
                f"not {type(handler).__name__}."
            )
    if address == 0:
        raise ValueError("The handler is a null pointer.")
    return address


def read_plugin_version(registry_name: str) -> tuple[int, int] | None:
    """Returns the FFI API version of the loaded plugin, or `None` when it is not known.

    A plugin reads the metadata of each handler that it registers, and the call for this
    contains the API of the plugin. The function registers a handler of cyxla that stores
    this API. `registry_name` is the name of the platform in the registry of XLA.
    """
    _runtime.register_ffi_handler(
        VERSION_PROBE_TARGET, _native.handler_address(), registry_name
    )
    return _native.reader_version()


def is_newer(version: tuple[int, int], supported: tuple[int, int]) -> bool:
    """Returns whether XLA with one FFI API version refuses a handler with another one."""
    return version[0] != supported[0] or version[1] > supported[1]


def apply_targets() -> int:
    """Registers the waiting targets of the loaded plugin's platform and returns their count.

    A handler that is too new for the plugin is stored in `refused` and is not registered. The
    first such handler of each version causes a warning.
    """
    global plugin_version
    if not _runtime.is_initialized():
        return 0
    platform = platform_key(_runtime.runtime_info().platform)
    registry_name = PLATFORM_REGISTRY_NAMES.get(platform, platform)
    count = 0
    for key, target in list(targets.items()):
        if target.platform != platform or key in applied or target.name in refused:
            continue
        if plugin_version is None:
            plugin_version = read_plugin_version(registry_name)
        version = _native.read_handler_version(target.handler)
        if version and plugin_version and is_newer(version, plugin_version):
            is_first = version not in refused.values()
            refused[target.name] = version
            if is_first:
                warnings.warn(
                    f"{explain_refusal(target.name)} Programs that call the "
                    "handlers of this version do not compile.",
                    stacklevel=3,
                )
            continue
        _runtime.register_ffi_handler(
            target.name, target.handler, registry_name, target.traits
        )
        applied.add(key)
        count += 1
    return count


def explain_refusal(name: str) -> str | None:
    """Returns why the loaded plugin does not accept a registered handler.

    The result is `None` for a target without a handler, and for a handler that the plugin
    accepts.
    """
    version = refused.get(name)
    if version is None or plugin_version is None:
        return None
    return (
        f"The handler of the FFI target {name} needs version {version[0]}.{version[1]} of "
        f"the XLA FFI API, but the PJRT plugin {plugin_name} supports versions up to "
        f"{plugin_version[0]}.{plugin_version[1]}. The installed version of jaxlib is "
        f"{importlib.metadata.version('jaxlib')}. Install a newer plugin, or an "
        "older release of the library that provides the handler."
    )


def register_ffi_target(
    name: str,
    handler: Any,
    platform: str = "cpu",
    *,
    command_buffer_compatible: bool = False,
) -> None:
    """Registers an FFI handler under a name, for programs that call that target.

    The signature follows `jax.ffi.register_ffi_target`, so a library can pass the same
    arguments to both. Registering twice with the same handler does nothing, and with
    another handler raises an error, as the plugin keeps a registration for the whole
    process. A handler for a platform other than the plugin's waits until a plugin for that
    platform loads. The argument is typed `Any` for the reason given at `handler_address`.
    The package that calls this function is recorded as the provider of the target.
    """
    add_target(name, handler, platform, command_buffer_compatible, calling_package())


def add_target(
    name: str,
    handler: Any,
    platform: str,
    command_buffer_compatible: bool,
    provider: str | None,
) -> None:
    """Registers a handler for a provider, which the callers of this function determine.

    The handler is typed `Any` for the reason given at `handler_address`.
    """
    key = (platform_key(platform), name)
    address = handler_address(handler)
    traits = COMMAND_BUFFER_COMPATIBLE if command_buffer_compatible else 0
    existing = targets.get(key)
    if existing is not None:
        if existing.handler != address:
            raise ValueError(
                f"The FFI target {name} on {key[0]} is registered with another handler."
            )
        return
    targets[key] = Target(name, address, key[0], traits, provider)
    apply_targets()


def target_provider(name: str, platform: str = "cpu") -> str | None:
    """Returns the package that registered a target, or `None` when it is not known.

    The provider is known for handlers that a library registered through
    `register_ffi_target` or `jax.ffi.register_ffi_target` after cyxla was imported. A
    handler that was read from the registry of JAX when the plugin started has none.
    """
    target = targets.get((platform_key(platform), name))
    return None if target is None else target.provider


def registry_targets(platform: str) -> list[tuple[str, Any, bool]]:
    """Returns the typed handlers in the registry of JAX for a platform.

    Each entry is a name, a handler and whether the handler is command buffer compatible.
    JAX keeps a registration in one of two places. Until the backend of the platform starts,
    `jaxlib.xla_client` queues it together with its traits. Afterwards it sits in the
    registry of jaxlib, which lists typed handlers as mappings of stages. A bare value would
    be an untyped handler and is skipped. Both places are private to jaxlib, so a version
    of jaxlib without them contributes nothing. The handler is typed `Any` for the reason
    given at `handler_address`.
    """
    from jaxlib import xla_client

    wanted = platform_key(platform)
    found: dict[str, tuple[Any, bool]] = {}
    queued: dict[str, list[tuple[str, Any, int, Any]]] = getattr(
        xla_client, "_custom_callback", {}
    )
    for queued_platform, entries in list(queued.items()):
        if platform_key(queued_platform) != wanted:
            continue
        for name, handler, api_version, traits in list(entries):
            if api_version >= 1:
                compatible = bool(int(traits) & COMMAND_BUFFER_COMPATIBLE)
                found[name] = (handler, compatible)
    with contextlib.suppress(ImportError, AttributeError):
        registry = importlib.import_module("jaxlib._jax")
        registry_name = PLATFORM_REGISTRY_NAMES.get(wanted, wanted)
        for name, handler in registry.custom_call_targets(registry_name).items():
            if isinstance(handler, Mapping):
                found.setdefault(name, (handler, False))
    return [
        (name, handler, compatible) for name, (handler, compatible) in found.items()
    ]


def jax_targets(platform: str) -> list[tuple[str, Any, bool]]:
    """Returns the typed handlers that JAX knows for a platform.

    These are the handlers in the registry of JAX, such as the ones that libraries
    registered with `jax.ffi.register_ffi_target`, and the ones that the modules of jaxlib
    ship. Each entry is a name, a handler and whether the handler is command buffer
    compatible. The handler is typed `Any` because it is an opaque object of the C API of
    Python.
    """
    wanted = platform_key(platform)
    found: dict[str, tuple[Any, bool]] = {}
    for module_name in JAXLIB_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        registrations: Callable[[], dict[str, list[tuple[str, Any, int]]]] | None = (
            getattr(module, "registrations", None)
        )
        if registrations is None:
            continue
        for module_platform, entries in registrations().items():
            if platform_key(module_platform) != wanted:
                continue
            for name, value, version in entries:
                if version >= 1:
                    found[name] = (value, False)
    found.update(
        {
            name: (handler, compatible)
            for name, handler, compatible in registry_targets(wanted)
        }
    )
    return [
        (name, handler, compatible) for name, (handler, compatible) in found.items()
    ]


def register_jax_targets(platform: str | None = None) -> int:
    """Registers the handlers that JAX knows, and returns how many were new.

    This covers the LAPACK kernels of jaxlib, which make `jnp.linalg` programs compile on
    the CPU, and everything else in the registry of JAX, such as the handlers of libraries
    that registered with `jax.ffi.register_ffi_target` before cyxla was imported. It also
    loads the LAPACK functions of SciPy that the kernels call. Handlers of the older untyped
    interface are left out, as the plugin cannot run them, and so are handlers that the
    plugin cannot take, which raise a warning. A plugin without FFI support gets none.
    """
    _runtime.ensure_initialized()
    if not _runtime.supports_ffi():
        return 0
    chosen = platform_key(platform or _runtime.runtime_info().platform)
    if chosen == "cpu":
        with contextlib.suppress(ImportError):
            importlib.import_module("jaxlib.cpu._lapack").initialize()
    before = len(targets)
    for name, handler, compatible in jax_targets(chosen):
        register_mirrored(name, handler, chosen, compatible)
    return len(targets) - before


def register_mirrored(
    name: str,
    handler: Any,
    platform: str,
    command_buffer_compatible: bool,
    provider: str | None = None,
) -> None:
    """Registers a handler of JAX, with a warning instead of an error if it cannot run.

    The handler is typed `Any` for the reason given at `handler_address`. The provider is
    `None` for handlers that were read from the registry of JAX, since nothing there tells
    which library registered them. Handlers that need the execution context of jaxlib are
    skipped without a warning.
    """
    if name in PYTHON_CALLBACK_TARGETS:
        return
    try:
        add_target(name, handler, platform, command_buffer_compatible, provider)
    except (ValueError, TypeError) as error:
        warnings.warn(
            f"The FFI target {name} is not available to cyxla: {error}",
            stacklevel=3,
        )


def mirror_jax_registrations() -> None:
    """Registers every typed handler that libraries register with JAX from now on.

    A library that supports JAX's FFI calls `jax.ffi.register_ffi_target` when it is
    imported. After this call, such a handler is also registered with the PJRT plugin, so
    the library works in programs that cyxla compiles without changes. Handlers of the
    older untyped interface are not covered. Registrations from before the call are not
    seen here, but loading the plugin registers them from the registry of JAX. Importing
    cyxla calls this unless `CYXLA_MIRROR_JAX` is `0`, and calling it again does nothing.
    """
    global jax_registration
    from jaxlib import xla_client

    if jax_registration is not None:
        return
    jax_registration = xla_client.register_custom_call_target
    original = jax_registration

    def mirrored(
        name: str,
        fn: Any,
        platform: str = "cpu",
        api_version: int = 0,
        traits: xla_client.CustomCallTargetTraits = xla_client.CustomCallTargetTraits.DEFAULT,
    ) -> None:
        original(name, fn, platform, api_version, traits)
        if api_version >= 1:
            register_mirrored(
                name,
                fn,
                platform,
                bool(int(traits) & COMMAND_BUFFER_COMPATIBLE),
                calling_package(),
            )

    # The module dictionary is written, because the type checker forbids assigning to a
    # function of a module.
    vars(xla_client)["register_custom_call_target"] = mirrored


def mirror_by_default() -> None:
    """Mirrors the registrations of JAX unless the environment turns that off."""
    if os.environ.get(MIRROR_ENVIRONMENT_VARIABLE) != "0":
        mirror_jax_registrations()
