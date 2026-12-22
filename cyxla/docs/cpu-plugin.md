# The CPU plugin package

`cyxla-pjrt-cpu` is a wheel that contains XLA's CPU plugin. It is registered under the
`cyxla.plugins` entry point, so no configuration is needed.

```bash
pip install cyxla[cpu]
```

## Platforms

Wheels are built for the same platforms as `jaxlib`. There is no `jaxlib` build for
macOS on x86-64, so there is none of this package either.

| Platform | Library |
| --- | --- |
| Linux x86-64 | `libpjrt_cpu.so` |
| Linux arm64 | `libpjrt_cpu.so` |
| macOS arm64 | `libpjrt_cpu.dylib` |
| Windows x86-64 | `pjrt_cpu.dll` |

The version of the package is the version of the JAX release whose XLA it contains. The
plugin can refuse the custom call handlers of a newer `jaxlib`, as the section on
[handler versions](guide/custom-calls.md#handler-versions) describes.

## The build

`build_plugin.py` checks out JAX at the release in `plugin.toml`. That release's
`MODULE.bazel` pins the XLA commit, with JAX's patches. JAX's own `build/build.py`
writes the Bazel options that `jaxlib` uses on the platform, and Bazel then builds the
targets in `bazel/BUILD.bazel` with them. The targets link the same CPU client as XLA's
`pjrt_c_api_cpu_plugin.so`, with the linker options of each system and an entry point
that has default visibility. `jaxlib` compiles with hidden visibility, which would hide
XLA's own definition of `GetPjrtApi`.

On Windows the build also uses the clang-cl compiler and the MSVC libraries of the
machine, and it passes the definitions that XLA's pinned Windows toolchain adds to every
compile. Bazel's repository rules link the LLVM sources with relative symlinks, which
Windows resolves against the wrong path, so the build script replaces them with
junctions before it builds.

A build without a cache takes hours, and a cold Windows build took about three hours.
The workflow reads the public cache of `jaxlib` and stores its own disk cache between
runs.

## Wheels

The build backend in `backend.py` creates a wheel from a prebuilt library and needs only
the standard library. It reads the platform and the wheel tag from the library itself,
using the newest glibc symbol version on Linux, the minimum system version on macOS, and
the machine type on Windows.

```bash
uv build --wheel -C library=library/libpjrt_cpu.so
```

`CYXLA_PJRT_CPU_LIBRARY` has the same effect as the `library` config setting, and is
useful when another tool runs the build. Without either, the backend downloads the
library for the current platform from the GitHub release of the version and checks it
against the hash in `plugin.toml`.

## Releases

Pushing a tag `cyxla-pjrt-cpu-v<version>` starts a workflow run that builds the four
libraries, attaches them to a GitHub release, and publishes the wheels and the sdist to
PyPI. After a release, the hashes printed by the workflow are added to `plugin.toml`, so
builds without a library can check the downloaded ones.
