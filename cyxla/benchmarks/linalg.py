"""Compares the run time of linear algebra programs for each value of `linalg`.

Run it with `uv run python benchmarks/linalg.py`. The script prints a Markdown table with
the median time per call in microseconds, for float64 matrices of several sizes.
"""

import statistics
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

import cyxla as cx
from cyxla._linalg import LINALG_OPTIONS, LinalgOption

SIZES = (8, 32, 128)
"""The numbers of rows and columns of the square test matrices."""

REPETITIONS = 200
"""The number of timed calls for each program."""

FUNCTIONS: dict[str, Callable[[ArrayLike], jax.Array]] = {
    "cholesky": jnp.linalg.cholesky,
    "solve": lambda matrix: jnp.linalg.solve(
        matrix, jnp.ones((jnp.shape(matrix)[0], 1))
    ),
    "eigh": lambda matrix: jnp.linalg.eigh(matrix)[1],
    "qr": lambda matrix: jnp.linalg.qr(matrix)[0],
    "svd": lambda matrix: jnp.linalg.svd(matrix)[0],
}
"""The functions to time, each on one symmetric positive definite matrix."""


def measure_call_time(
    function: Callable[[ArrayLike], jax.Array], matrix: np.ndarray, linalg: LinalgOption
) -> float:
    """Returns the median time in microseconds of one call to the compiled program."""
    shapes = [jax.ShapeDtypeStruct(matrix.shape, matrix.dtype)]
    program = cx.lower(function, shapes, linalg=linalg)
    executable, _ = cx.compile_program(program, disk_cache=False)
    executable.warm_up([matrix])
    durations = []
    for _ in range(REPETITIONS):
        start = time.perf_counter()
        executable.run([matrix])
        durations.append(time.perf_counter() - start)
    return statistics.median(durations) * 1e6


def print_table() -> None:
    """Prints the median call times as a Markdown table."""
    jax.config.update("jax_enable_x64", True)
    cx.initialize(platform="cpu")
    generator = np.random.default_rng(0)
    print("| function | size | " + " | ".join(LINALG_OPTIONS) + " |")
    print("|---|---:|" + "---:|" * len(LINALG_OPTIONS))
    for name, function in FUNCTIONS.items():
        for size in SIZES:
            random = generator.normal(size=(size, size))
            matrix = random @ random.T + size * np.eye(size)
            times = [
                measure_call_time(function, matrix, linalg) for linalg in LINALG_OPTIONS
            ]
            cells = " | ".join(f"{value:.0f}" for value in times)
            print(f"| {name} | {size} | {cells} |")


if __name__ == "__main__":
    print_table()
