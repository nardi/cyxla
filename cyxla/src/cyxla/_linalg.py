"""Lowering rules for JAX linear algebra primitives without the jaxlib LAPACK kernels.

On the CPU, JAX lowers the linear algebra primitives, such as `cholesky` and `eigh`, to
custom calls to LAPACK kernels in jaxlib. A program with these calls runs only in a
process that has imported jaxlib. `lower` passes the rules in this module to
`jax.export` for `linalg="portable"` and `linalg="eigen"`, which replace the custom
calls. The rules apply only to the one export, so they do not change the lowering of
other programs.

The portable rules are the generic JAX rules, and the TPU rules where JAX has no generic
rule. XLA compiles them to plain operations. The Eigen rules call the kernels in
`linalg/eigen_kernels.cc` as native functions.

Both rule sets read the private JAX modules `jax._src.interpreters.mlir` and
`jax._src.lax.linalg`. JAX can change these modules in any release, and then these two
options can fail. The option `"lapack"` does not use this module.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

from cyxla import _native_functions

if TYPE_CHECKING:
    import jax

__all__ = ["LINALG_OPTIONS", "LinalgOption", "select_lowering_rules"]

LinalgOption = Literal["lapack", "portable", "eigen"]
"""The values that `lower` accepts for `linalg`."""

LINALG_OPTIONS: tuple[LinalgOption, ...] = ("lapack", "portable", "eigen")
"""The values that `lower` accepts for `linalg`, with the default first."""

LoweringRule = Callable[..., Any]
"""A JAX lowering rule, which takes a lowering context and MLIR values.

The arguments are typed `Any` because the context and the values are internal JAX classes.
"""


def find_cpu_linalg_primitives() -> list[Any]:
    """Returns the JAX linear algebra primitives that have a rule for the CPU.

    The primitives are typed `Any` because `jax.extend.core.Primitive` is the public name of
    an internal class.
    """
    from jax._src import core
    from jax._src.interpreters import mlir
    from jax._src.lax import linalg

    cpu_rules = mlir._platform_specific_lowerings["cpu"]
    return [
        value
        for value in vars(linalg).values()
        if isinstance(value, core.Primitive) and value in cpu_rules
    ]


def create_unsupported_rule(primitive: Any, linalg: LinalgOption) -> LoweringRule:
    """Returns a lowering rule that raises an error which names the primitive."""

    def rule(context: Any, *arguments: Any, **parameters: Any) -> Any:
        raise NotImplementedError(
            f'The primitive {primitive.name} has no lowering for linalg="{linalg}", '
            'because it needs LAPACK. Use linalg="lapack" for this function.'
        )

    return rule


def collect_portable_rules(linalg: LinalgOption) -> dict[Any, LoweringRule]:
    """Returns the rules that lower each CPU linear algebra primitive without LAPACK.

    A primitive without a generic rule or a TPU rule gets a rule that raises an error.
    """
    from jax._src.interpreters import mlir

    tpu_rules = mlir._platform_specific_lowerings["tpu"]
    rules: dict[Any, LoweringRule] = {}
    for primitive in find_cpu_linalg_primitives():
        entry = mlir._lowerings.get(primitive) or tpu_rules.get(primitive)
        rules[primitive] = (
            create_unsupported_rule(primitive, linalg) if entry is None else entry.rule
        )
    return rules


def describe_result(value: "jax.Array", shape: Sequence[int], dtype: Any = None) -> Any:
    """Returns the `jax.ShapeDtypeStruct` of a result, in the dtype of `value` by default."""
    import jax

    return jax.ShapeDtypeStruct(tuple(shape), value.dtype if dtype is None else dtype)


def find_real_dtype(value: "jax.Array") -> Any:
    """Returns the real dtype that has the precision of the dtype of `value`."""
    import jax.numpy as jnp

    return jnp.finfo(value.dtype).dtype


def transpose_matrices(value: "jax.Array") -> "jax.Array":
    """Returns a batch of matrices with the last two axes swapped."""
    import jax.numpy as jnp

    return jnp.swapaxes(value, -1, -2)


def check_full_subset(subset_by_index: Any, size: int, primitive: str) -> None:
    """Raises a `NotImplementedError` for a subset of the eigenvalues or singular values."""
    if subset_by_index is not None and tuple(subset_by_index) != (0, size):
        raise NotImplementedError(
            f'The primitive {primitive} with subset_by_index has no lowering for linalg="eigen".'
        )


def call_cholesky_kernel(operand: "jax.Array", **parameters: Any) -> "jax.Array":
    """Calls the Eigen kernel for `cholesky`, which reads the lower triangle."""
    return _native_functions.native_call(
        "cyxla.linalg.cholesky", describe_result(operand, operand.shape), operand
    )


def call_triangular_solve_kernel(
    matrix: "jax.Array",
    right: "jax.Array",
    *,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    conjugate_a: bool,
    unit_diagonal: bool,
    **parameters: Any,
) -> "jax.Array":
    """Calls the Eigen kernel for `triangular_solve` after it rewrites the options.

    The kernel solves `a x = b` for a lower or upper triangle. A transposed or conjugated
    `a` is computed here, and `x a = b` is solved as `a^T x^T = b^T`.
    """
    import jax.numpy as jnp

    if conjugate_a:
        matrix = jnp.conj(matrix)
    if transpose_a:
        matrix, lower = transpose_matrices(matrix), not lower
    if not left_side:
        matrix, lower = transpose_matrices(matrix), not lower
        right = transpose_matrices(right)
    solution = _native_functions.native_call(
        "cyxla.linalg.triangular_solve",
        describe_result(right, right.shape),
        matrix,
        right,
        lower=int(lower),
        unit_diagonal=int(unit_diagonal),
    )
    return solution if left_side else transpose_matrices(solution)


def call_lu_kernel(operand: "jax.Array", **parameters: Any) -> list["jax.Array"]:
    """Calls the Eigen kernel for `lu`, which returns the factors, pivots and permutation."""
    import numpy as np

    *batch, rows, columns = operand.shape
    return _native_functions.native_call(
        "cyxla.linalg.lu",
        (
            describe_result(operand, operand.shape),
            describe_result(operand, (*batch, min(rows, columns)), np.int32),
            describe_result(operand, (*batch, rows), np.int32),
        ),
        operand,
    )


def call_eigh_kernel(
    operand: "jax.Array",
    *,
    lower: bool,
    subset_by_index: Any = None,
    **parameters: Any,
) -> list["jax.Array"]:
    """Calls the Eigen kernel for `eigh`, which reads the lower triangle.

    The upper triangle of a Hermitian matrix is the lower triangle of its adjoint. The
    kernel always sorts the eigenvalues, which also satisfies `sort_eigenvalues=False`.
    """
    import jax.numpy as jnp

    size = operand.shape[-1]
    check_full_subset(subset_by_index, size, "eigh")
    if not lower:
        operand = jnp.conj(transpose_matrices(operand))
    return _native_functions.native_call(
        "cyxla.linalg.eigh",
        (
            describe_result(operand, operand.shape),
            describe_result(operand, operand.shape[:-1], find_real_dtype(operand)),
        ),
        operand,
    )


def call_geqrf_kernel(operand: "jax.Array", **parameters: Any) -> list["jax.Array"]:
    """Calls the Eigen kernel for `geqrf`, which returns the LAPACK compact QR form."""
    *batch, rows, columns = operand.shape
    return _native_functions.native_call(
        "cyxla.linalg.geqrf",
        (
            describe_result(operand, operand.shape),
            describe_result(operand, (*batch, min(rows, columns))),
        ),
        operand,
    )


def call_householder_product_kernel(
    vectors: "jax.Array", taus: "jax.Array", **parameters: Any
) -> "jax.Array":
    """Calls the Eigen kernel for `householder_product`."""
    return _native_functions.native_call(
        "cyxla.linalg.householder_product",
        describe_result(vectors, vectors.shape),
        vectors,
        taus,
    )


def call_svd_kernel(
    operand: "jax.Array",
    *,
    full_matrices: bool,
    compute_uv: bool,
    subset_by_index: Any = None,
    **parameters: Any,
) -> list["jax.Array"]:
    """Calls the Eigen kernel for `svd`, with the vectors if `compute_uv` is set."""
    *batch, rows, columns = operand.shape
    size = min(rows, columns)
    check_full_subset(subset_by_index, size, "svd")
    results = [describe_result(operand, (*batch, size), find_real_dtype(operand))]
    if compute_uv:
        results.append(
            describe_result(operand, (*batch, rows, rows if full_matrices else size))
        )
        results.append(
            describe_result(
                operand, (*batch, columns if full_matrices else size, columns)
            )
        )
    return list(
        _native_functions.native_call(
            "cyxla.linalg.svd",
            tuple(results),
            operand,
            full_matrices=int(full_matrices),
            compute_uv=int(compute_uv),
        )
    )


def collect_eigen_rules() -> dict[Any, LoweringRule]:
    """Returns the rules that lower the linear algebra primitives to the Eigen kernels.

    The other primitives get their portable rule, or a rule that raises an error.
    """
    from jax._src.interpreters import mlir
    from jax._src.lax import linalg

    rules = collect_portable_rules("eigen")
    rules[linalg.cholesky_p] = mlir.lower_fun(
        call_cholesky_kernel, multiple_results=False
    )
    rules[linalg.triangular_solve_p] = mlir.lower_fun(
        call_triangular_solve_kernel, multiple_results=False
    )
    rules[linalg.lu_p] = mlir.lower_fun(call_lu_kernel, multiple_results=True)
    rules[linalg.eigh_p] = mlir.lower_fun(call_eigh_kernel, multiple_results=True)
    rules[linalg.geqrf_p] = mlir.lower_fun(call_geqrf_kernel, multiple_results=True)
    rules[linalg.householder_product_p] = mlir.lower_fun(
        call_householder_product_kernel, multiple_results=False
    )
    rules[linalg.svd_p] = mlir.lower_fun(call_svd_kernel, multiple_results=True)
    return rules


def select_lowering_rules(
    linalg: LinalgOption,
) -> tuple[tuple[Any, LoweringRule], ...] | None:
    """Returns the rules that `lower` passes to `jax.export` for a value of `linalg`.

    The result is `None` for `lapack`, which keeps the JAX rules.
    """
    match linalg:
        case "lapack":
            return None
        case "portable":
            return tuple(collect_portable_rules("portable").items())
        case "eigen":
            return tuple(collect_eigen_rules().items())
        case _:
            options = ", ".join(f'"{option}"' for option in LINALG_OPTIONS)
            raise ValueError(
                f"The `linalg` argument is one of {options}, not {linalg!r}."
            )
