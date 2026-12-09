# Record format

This page specifies the files that `BundleWriter` writes and the program records that
`pack_program` returns. A program that does not use Python can read the file and load
the programs with the PJRT C API. The page describes version 1 of the bundle layout and
version 2 of the record.

## Bundle layout

A bundle starts with a prefix of 20 bytes. All integers in the prefix are little-endian.

| Offset | Size | Contents |
|---:|---:|---|
| 0 | 8 | The bytes `CYXLABND` |
| 8 | 4 | The format version, an unsigned integer, which is 1 |
| 12 | 8 | The size of the header in bytes, an unsigned integer |
| 20 | header size | The header, as UTF-8 JSON |

The data section starts at the first multiple of 64 bytes after the header. The space
between the header and the data section contains zero bytes. The header is a JSON object
with these fields:

| Field | Type | Contents |
|---|---|---|
| `kind` | string | The kind of object in the file, such as `xipopt.problem` |
| `version` | integer | The version of the payload layout that the writing library uses |
| `meta` | object | The JSON data from the library, which contains the program records |
| `blobs` | object | For each blob name, a list `[offset, size, crc32]` |

The offset of a blob is relative to the start of the data section, and it is a multiple
of 64. The checksum is the zlib CRC-32 over the bytes in the blob. The library that
wrote the file decides where the records are in `meta`.

## Program records

A record is a JSON object with the fields below. A record without a `version` field has
version 1. Version 1 records do not have the fields `compile_options`,
`bound_arguments`, `argument_names` and `result_names`. `load_program` refuses a record
that has a version higher than the version it reads.

| Field | Type | Contents |
|---|---|---|
| `version` | integer | The record version, which is 2 |
| `name` | string | The name of the program, which is also the prefix of its blob names |
| `platform` | string | The platform that the program was lowered for, such as `cpu` |
| `input_types` | list | A list `[dtype, shape]` for each flat argument, in order |
| `custom_calls` | list | The names of the custom call targets that the program calls |
| `registered_targets` | object | The provider of each target that a library registered |
| `native_functions` | object | The provider of each native function that the program calls |
| `code` | string | The name of the blob that contains the StableHLO |
| `executables` | object | For each target key, the name of the blob with the executable |
| `compile_options` | string | The name of the blob that contains the compile options |
| `bound_arguments` | object | For each bound argument, its position, blob and tree fingerprint |
| `argument_names` | list | Optional. The name of each flat argument, in order |
| `result_names` | list | Optional. The name of each flat result, in order |

A dtype in `input_types` has the name that NumPy gives it, such as `float32`, `int64`,
`bool` or `complex128`. A shape is a list of integers.

The values in `registered_targets` and `native_functions` are objects with the fields
`provider` and `version`. `provider` is the name of the Python package that registered
the function, and `version` is the version of its distribution. Either one is `null`
when it is not known. The cyxla Eigen kernels have the provider `cyxla`.

The `code` blob contains StableHLO as a portable artifact, which
`stablehlo.deserialize_portable_artifact` reads. A PJRT plugin compiles it with the
program format `mlir`.

A target key is a string that identifies the plugin and the machine that compiled an
executable. It contains the fields of `TargetFingerprint`, separated by `|`. These are
the platform, the operating system, the processor architecture, the plugin distribution
with its version, the size of the plugin library in bytes, and the version of the PJRT C
API.

The `compile_options` blob contains a serialized `xla.CompileOptionsProto` for one
replica and one partition. It is the same message that `compile_program` passes to the
plugin.

Each value in `bound_arguments` is an object with these fields:

| Field | Type | Contents |
|---|---|---|
| `index` | integer | The position of the argument among all flat arguments |
| `blob` | string | The name of the blob that contains the value |
| `fingerprint` | list or `null` | A list `[path, shape]` for each leaf in the tree of the value |

The blob of a bound argument contains the elements of the array in C order, with the
dtype and the shape at position `index` of `input_types`. The byte order is
little-endian on all platforms that cyxla supports. A bound argument is still an
argument of the executable, so the executable takes all arguments in `input_types`.

The record does not contain the result types. The executable returns them, for example
through `PJRT_Executable_OutputElementTypes` and `PJRT_Executable_OutputDimensions`.

## Loading steps

A reader loads a program in these steps:

1. Read the prefix and the header, and check the magic bytes, the format version, `kind`
   and `version`.
2. Check that `version` in the record is 2 or lower.
3. Register the handler for each target in `registered_targets` and each function in
   `native_functions`. The plugin contains the other targets in `custom_calls`, except
   `cyxla_native_function`. That target is the handler that calls the native functions,
   and the reader registers it as well.
4. Find the key of the current target in `executables`. If the key is there, load the
   blob with `PJRT_Executable_DeserializeAndLoad`.
5. If the key is not there, or the plugin rejects the executable, compile the `code`
   blob with `PJRT_Client_Compile` and the `compile_options` blob.
6. To execute the program, put the value of each bound argument at its `index`, and put
   the other arguments at the remaining positions in order.

The CRC in the header detects a damaged blob, but it does not detect a file that was
changed deliberately. A serialized executable contains machine code, so a reader must
load only files that it trusts.
