"""Tests for the `linalg` argument in `lower`, against the JAX LAPACK lowering."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import run_python
from jax import lax
from jax.typing import ArrayLike

import cyxla as cx
from cyxla._linalg import LINALG_OPTIONS, LinalgOption, select_lowering_rules

DTYPES = (np.float32, np.float64, np.complex64, np.complex128)
"""The dtypes that the Eigen kernels support."""

MODES: tuple[LinalgOption, ...] = ("portable", "eigen")
"""The values of `linalg` that replace the LAPACK kernels."""

BATCH = (2, 3)
"""The batch shape of the test matrices."""

BLOCKED_SIZES = (20, 60)
"""Matrix sizes above the limits at which Eigen starts to use blocked algorithms.

`BDCSVD` divides a matrix with more than 16 columns, and the Householder functions apply
blocks of 48 reflections.
"""


def tolerance(dtype: Any) -> float:
    """Returns the absolute tolerance for results in `dtype`."""
    return 2e-4 if np.finfo(dtype).bits <= 32 else 1e-10


def random_matrix(shape: Sequence[int], dtype: Any, seed: int = 0) -> np.ndarray:
    """Returns a random matrix with entries of order one, complex if `dtype` is complex."""
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=shape)
    if np.issubdtype(dtype, np.complexfloating):
        matrix = matrix + 1j * generator.normal(size=shape)
    return matrix.astype(dtype)


def positive_definite(size: int, dtype: Any) -> np.ndarray:
    """Returns a batch of well-conditioned Hermitian positive definite matrices."""
    matrix = random_matrix((*BATCH, size, size), dtype)
    product = matrix @ np.conj(np.swapaxes(matrix, -1, -2))
    return (product + size * np.eye(size)).astype(dtype)


def run_lowered(
    function: Callable[..., Any], arguments: Sequence[np.ndarray], linalg: LinalgOption
) -> list[np.ndarray]:
    """Lowers `function` with `linalg`, compiles it and runs it on `arguments`."""
    shapes = [jax.ShapeDtypeStruct(item.shape, item.dtype) for item in arguments]
    program = cx.lower(function, shapes, linalg=linalg)
    assert "lapack" not in program.text
    executable, _ = cx.compile_program(program, disk_cache=False)
    return executable.run(list(arguments))


def vector_tolerance(dtype: Any, linalg: LinalgOption) -> float:
    """Returns the absolute tolerance for a matrix computed from eigenvectors or singular vectors.

    The portable rules compute the vectors with iterations that stop at a relative error of
    about `1e-7` in 64-bit precision. The test matrices have entries up to about 10.
    """
    return 1e-5 if linalg == "portable" else tolerance(dtype)


def assert_close(
    actual: Any, expected: Any, dtype: Any, absolute: float | None = None
) -> None:
    """Checks that two results agree within `absolute`, or the tolerance for `dtype`."""
    np.testing.assert_allclose(
        np.asarray(actual),
        np.asarray(expected),
        atol=tolerance(dtype) if absolute is None else max(absolute, tolerance(dtype)),
        rtol=0,
    )


def adjoint(matrix: np.ndarray) -> np.ndarray:
    """Returns the conjugate transpose of a batch of matrices."""
    return np.conj(np.swapaxes(matrix, -1, -2))


@pytest.mark.parametrize("linalg", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_cholesky(linalg: LinalgOption, dtype: Any) -> None:
    """Checks the Cholesky factor of a batch of positive definite matrices."""
    matrix = positive_definite(4, dtype)
    (factor,) = run_lowered(lax.linalg.cholesky, [matrix], linalg)
    assert_close(factor, lax.linalg.cholesky(jnp.asarray(matrix)), dtype)


@pytest.mark.parametrize("linalg", MODES)
def test_cholesky_failure_is_nan(linalg: LinalgOption) -> None:
    """Checks that a matrix which is not positive definite has NaN in the lower triangle."""
    matrix = -np.eye(3)
    (factor,) = run_lowered(lax.linalg.cholesky, [matrix], linalg)
    assert np.isnan(factor[np.tril_indices(3)]).all()


@pytest.mark.parametrize("linalg", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(4, 4), (5, 3), (3, 5)])
def test_lu(linalg: LinalgOption, dtype: Any, shape: tuple[int, int]) -> None:
    """Checks the factors, pivots and permutation of square and rectangular matrices."""
    matrix = random_matrix((*BATCH, *shape), dtype)
    factors, pivots, permutation = run_lowered(lax.linalg.lu, [matrix], linalg)
    expected = lax.linalg.lu(matrix)
    assert_close(factors, expected[0], dtype)
    np.testing.assert_array_equal(pivots, expected[1])
    np.testing.assert_array_equal(permutation, expected[2])


@pytest.mark.parametrize("linalg", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("left_side", [True, False])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("transpose_a", [True, False])
@pytest.mark.parametrize("conjugate_a", [True, False])
@pytest.mark.parametrize("unit_diagonal", [True, False])
def test_triangular_solve(
    linalg: LinalgOption,
    dtype: Any,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    conjugate_a: bool,
    unit_diagonal: bool,
) -> None:
    """Checks each combination of the `triangular_solve` options."""
    matrix = random_matrix((*BATCH, 4, 4), dtype) + 4 * np.eye(4, dtype=dtype)
    right = random_matrix((*BATCH, 4, 2) if left_side else (*BATCH, 2, 4), dtype, 1)
    options = dict(
        left_side=left_side,
        lower=lower,
        transpose_a=transpose_a,
        conjugate_a=conjugate_a,
        unit_diagonal=unit_diagonal,
    )

    def solve(a: ArrayLike, b: ArrayLike) -> jax.Array:
        return lax.linalg.triangular_solve(a, b, **options)

    (solution,) = run_lowered(solve, [matrix, right], linalg)
    assert_close(solution, solve(matrix, right), dtype)


@pytest.mark.parametrize("linalg", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lower", [True, False])
def test_eigh(linalg: LinalgOption, dtype: Any, lower: bool) -> None:
    """Checks the eigenvalues, and that the eigenvectors reconstruct the matrix.

    The triangle that `eigh` does not read is filled with other values, so a kernel that
    reads it gives a different result.
    """
    matrix = positive_definite(4, dtype)
    noise = random_matrix(matrix.shape, dtype, 2)
    unused = np.triu(noise, 1) if lower else np.tril(noise, -1)
    vectors, values = run_lowered(
        lambda x: lax.linalg.eigh(x, lower=lower, symmetrize_input=False),
        [matrix + unused],
        linalg,
    )
    assert_close(values, np.linalg.eigvalsh(matrix), dtype)
    reconstructed = (vectors * values[..., None, :]) @ adjoint(vectors)
    assert_close(reconstructed, matrix, dtype, vector_tolerance(dtype, linalg))


@pytest.mark.parametrize("linalg", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (4, 4)])
def test_geqrf_and_householder_product(
    linalg: LinalgOption, dtype: Any, shape: tuple[int, int]
) -> None:
    """Checks the LAPACK compact QR form and the product of its reflectors."""
    matrix = random_matrix((*BATCH, *shape), dtype)

    def factorize(x: ArrayLike) -> tuple[jax.Array, jax.Array, jax.Array]:
        compact, taus = jnp.linalg.qr(x, mode="raw")
        compact = jnp.swapaxes(compact, -1, -2)
        vectors = compact[..., : min(shape)]
        return compact, taus, lax.linalg.householder_product(vectors, taus)

    compact, taus, product = run_lowered(factorize, [matrix], linalg)
    expected = factorize(matrix)
    assert_close(compact, expected[0], dtype)
    assert_close(taus, expected[1], dtype)
    assert_close(product, expected[2], dtype)


@pytest.mark.parametrize("linalg", MODES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5, 3), (3, 5)])
@pytest.mark.parametrize("full_matrices", [True, False])
def test_svd(
    linalg: LinalgOption, dtype: Any, shape: tuple[int, int], full_matrices: bool
) -> None:
    """Checks the singular values, the shapes of the vectors and the reconstruction."""
    matrix = random_matrix((*BATCH, *shape), dtype)
    left, values, right = run_lowered(
        lambda x: lax.linalg.svd(x, full_matrices=full_matrices), [matrix], linalg
    )
    expected = lax.linalg.svd(matrix, full_matrices=full_matrices)
    assert left.shape == expected[0].shape
    assert_close(values, expected[1], dtype)
    assert right.shape == expected[2].shape
    size = min(shape)
    reconstructed = (left[..., :size] * values[..., None, :]) @ right[..., :size, :]
    assert_close(reconstructed, matrix, dtype, vector_tolerance(dtype, linalg))


@pytest.mark.parametrize("linalg", MODES)
def test_svd_values_only(linalg: LinalgOption) -> None:
    """Checks the singular values without the vectors."""
    matrix = random_matrix((*BATCH, 4, 3), np.float64)
    (values,) = run_lowered(
        lambda x: lax.linalg.svd(x, compute_uv=False), [matrix], linalg
    )
    assert_close(values, np.linalg.svd(matrix, compute_uv=False), np.float64)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size", BLOCKED_SIZES)
def test_eigen_blocked_algorithms(dtype: Any, size: int) -> None:
    """Checks the decompositions of matrices for which Eigen uses blocked algorithms."""
    matrix = positive_definite(size, dtype)

    def decompose(x: ArrayLike) -> list[jax.Array]:
        left, values, right = jnp.linalg.svd(x, full_matrices=False)
        orthogonal, triangular = jnp.linalg.qr(x)
        eigenvalues, vectors = jnp.linalg.eigh(x)
        factor = jnp.linalg.cholesky(x)
        return [
            (left * values[..., None, :]) @ right,
            orthogonal @ triangular,
            (vectors * eigenvalues[..., None, :])
            @ jnp.conj(jnp.swapaxes(vectors, -1, -2)),
            factor @ jnp.conj(jnp.swapaxes(factor, -1, -2)),
            x @ jnp.linalg.inv(x),
        ]

    *products, identity = run_lowered(decompose, [matrix], "eigen")
    scale = np.abs(matrix).max()
    for product in products:
        assert_close(product / scale, matrix / scale, dtype)
    assert_close(identity, np.broadcast_to(np.eye(size), matrix.shape), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
@pytest.mark.parametrize("full_matrices", [True, False])
def test_eigen_svd_of_an_empty_matrix(
    dtype: Any, shape: tuple[int, int], full_matrices: bool
) -> None:
    """Checks that the full factors of a matrix without elements are identity matrices."""
    matrix = np.zeros((*BATCH, *shape), dtype)
    results = run_lowered(
        lambda x: lax.linalg.svd(x, full_matrices=full_matrices), [matrix], "eigen"
    )
    expected = lax.linalg.svd(matrix, full_matrices=full_matrices)
    for actual, wanted in zip(results, expected, strict=True):
        assert actual.shape == wanted.shape
        assert_close(actual, wanted, dtype)
    (values,) = run_lowered(
        lambda x: lax.linalg.svd(x, compute_uv=False), [matrix], "eigen"
    )
    assert values.shape == (*BATCH, 0)


@pytest.mark.parametrize("linalg", MODES)
def test_numpy_functions(linalg: LinalgOption) -> None:
    """Checks `jnp.linalg` functions that combine the primitives."""
    matrix = positive_definite(4, np.float64)

    def combined(x: ArrayLike) -> list[jax.Array]:
        return [
            jnp.linalg.solve(x, jnp.ones((*BATCH, 4, 1))),
            jnp.linalg.inv(x),
            jnp.linalg.det(x),
            jnp.linalg.qr(x)[1],
        ]

    for actual, expected in zip(
        run_lowered(combined, [matrix], linalg), combined(matrix)
    ):
        assert_close(actual, expected, np.float64)


@pytest.mark.parametrize("linalg", MODES)
def test_primitive_without_a_rule(linalg: LinalgOption) -> None:
    """Checks that `eig`, which has only a LAPACK rule, raises an error that names it."""
    shapes = [jax.ShapeDtypeStruct((3, 3), np.float64)]
    with pytest.raises(NotImplementedError, match="The primitive eig has no lowering"):
        cx.lower(jnp.linalg.eig, shapes, linalg=linalg)


def test_eigen_subset_is_refused() -> None:
    """Checks that a subset of the eigenvalues or singular values raises an error."""
    shapes = [jax.ShapeDtypeStruct((4, 4), np.float64)]
    with pytest.raises(NotImplementedError, match="eigh with subset_by_index"):
        cx.lower(
            lambda x: lax.linalg.eigh(x, subset_by_index=(0, 2)), shapes, linalg="eigen"
        )
    with pytest.raises(NotImplementedError, match="svd with subset_by_index"):
        cx.lower(
            lambda x: lax.linalg.svd(x, full_matrices=False, subset_by_index=(0, 2)),
            shapes,
            linalg="eigen",
        )


def test_invalid_options_are_refused() -> None:
    """Checks the errors for an unknown value and for a platform other than the CPU."""
    shapes = [jax.ShapeDtypeStruct((3, 3), np.float64)]
    with pytest.raises(ValueError, match="linalg"):
        cx.lower(jnp.linalg.inv, shapes, linalg="mkl")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="applies to the CPU only"):
        cx.lower(jnp.linalg.inv, shapes, platform="cuda", linalg="eigen")


def test_rules_replace_each_primitive() -> None:
    """Checks that `lapack` replaces no rule, and that the others replace the same ones."""
    assert select_lowering_rules("lapack") is None
    portable = select_lowering_rules("portable")
    eigen = select_lowering_rules("eigen")
    assert portable is not None and eigen is not None
    assert {rule[0] for rule in portable} == {rule[0] for rule in eigen}
    assert lax.linalg.cholesky_p in dict(eigen)


def test_lapack_lowering_is_unchanged() -> None:
    """Checks that the default calls LAPACK, and that the options give other programs."""
    shapes = [jax.ShapeDtypeStruct((3, 3), np.float64)]
    texts = {
        linalg: cx.lower(jnp.linalg.inv, shapes, linalg=linalg).text
        for linalg in LINALG_OPTIONS
    }
    assert "lapack" in texts["lapack"]
    assert len(set(texts.values())) == 3


def test_eigen_program_round_trip() -> None:
    """Checks that a program with the Eigen kernels stores and loads with its functions."""
    matrix = positive_definite(3, np.float64)
    shapes = [jax.ShapeDtypeStruct(matrix.shape, matrix.dtype)]
    program = cx.lower(jnp.linalg.cholesky, shapes, linalg="eigen")
    executable, _ = cx.compile_program(program, disk_cache=False)
    writer = cx.BundleWriter("test.linalg", 1)
    record = cx.pack_program(writer, "cholesky", executable)
    assert record["native_functions"] == {
        "cyxla.linalg.cholesky": {"provider": "cyxla", "version": None}
    }
    bundle = cx.Bundle(writer.to_bytes({"record": record}), "test.linalg", 1)
    loaded, _ = cx.load_program(bundle, bundle.meta["record"])
    (factor,) = loaded.run([matrix])
    assert_close(factor, np.linalg.cholesky(matrix), np.float64)


LOADER = """
import sys

import numpy as np

import cyxla as cx

cx.initialize(platform="cpu", jax_targets=False)
bundle = cx.Bundle.read(sys.argv[1], "test.linalg", 1)
record = bundle.meta["record"]
cx.check_targets([record])
executable, statistics = cx.load_program(bundle, record)
assert statistics.loaded == 1, statistics
(inverse,) = executable.run([2.0 * np.eye(3)])
assert np.allclose(inverse, 0.5 * np.eye(3)), inverse
assert "jax" not in sys.modules
"""
"""Loads an Eigen program in a process that does not import JAX."""


def test_eigen_program_runs_without_jax(tmp_path: Path) -> None:
    """Checks that a stored Eigen program loads without JAX and the jaxlib handlers."""
    shapes = [jax.ShapeDtypeStruct((3, 3), np.float64)]
    program = cx.lower(jnp.linalg.inv, shapes, linalg="eigen")
    executable, _ = cx.compile_program(program, disk_cache=False)
    writer = cx.BundleWriter("test.linalg", 1)
    path = tmp_path / "inverse.bundle"
    writer.write(path, {"record": cx.pack_program(writer, "inverse", executable)})
    loaded = run_python(f"import sys; sys.argv = ['loader', {str(path)!r}]\n" + LOADER)
    assert loaded.returncode == 0, loaded.stdout + loaded.stderr
