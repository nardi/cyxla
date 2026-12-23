// The cyxla linear algebra kernels, as native functions that use Eigen.
//
// Each kernel computes one JAX linear algebra primitive for float32, float64, complex64
// and complex128. The last two dimensions of an argument are the matrix, and the kernel
// loops over the other dimensions, which are the batch. The arrays are row major, as
// XLA passes them. The rules in `cyxla/_linalg.py` transpose or conjugate the arguments
// where a primitive has options, so the kernels only have the options that change the
// algorithm.
//
// A decomposition that fails writes NaN to all of its results and does not return an
// error, as the JAX LAPACK kernels do. Each thread has one Eigen solver per kernel and
// type. A later call with the same size uses the memory in that solver again, so most
// kernels do not allocate after the first call. A solver keeps the memory for the last
// matrix size until its thread ends, so a large matrix occupies memory in each thread that
// factored one.

#include "eigen_kernels.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Householder>
#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

template <typename T>
using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

template <typename T>
using RowMajorMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <typename T>
using MatrixMap = Eigen::Map<RowMajorMatrix<T>>;

template <typename T>
using ConstMatrixMap = Eigen::Map<const RowMajorMatrix<T>>;

template <typename T>
using Vector = Eigen::Matrix<T, Eigen::Dynamic, 1>;

template <typename T>
using VectorMap = Eigen::Map<Vector<T>>;

template <typename T>
using Real = typename Eigen::NumTraits<T>::Real;

// The number of matrices in an array and the size of each matrix.
struct BatchShape {
  int64_t count;
  int64_t rows;
  int64_t columns;
};

BatchShape read_batch_shape(const CyxlaNativeArray& array) {
  BatchShape shape{1, array.dimensions[array.rank - 2], array.dimensions[array.rank - 1]};
  for (int64_t axis = 0; axis < array.rank - 2; ++axis) {
    shape.count *= array.dimensions[axis];
  }
  return shape;
}

// Returns NaN in the type of the matrix. A complex NaN has NaN in both parts.
template <typename T>
T create_nan() {
  const Real<T> value = std::numeric_limits<Real<T>>::quiet_NaN();
  if constexpr (Eigen::NumTraits<T>::IsComplex) {
    return T(value, value);
  } else {
    return T(value);
  }
}

// Returns the integer value of a scalar attribute, or 0 if the call has no such attribute.
int64_t read_integer_attribute(const CyxlaNativeAttribute* attributes, int64_t count,
                               const char* name) {
  for (int64_t position = 0; position < count; ++position) {
    const CyxlaNativeAttribute& attribute = attributes[position];
    if (std::strcmp(attribute.name, name) != 0 ||
        attribute.kind != CYXLA_NATIVE_ATTRIBUTE_SCALAR) {
      continue;
    }
    switch (attribute.dtype) {
      case CYXLA_NATIVE_PRED:
      case CYXLA_NATIVE_S8:
      case CYXLA_NATIVE_U8:
        return *static_cast<const uint8_t*>(attribute.value);
      case CYXLA_NATIVE_S32:
        return *static_cast<const int32_t*>(attribute.value);
      case CYXLA_NATIVE_S64:
        return *static_cast<const int64_t*>(attribute.value);
      default:
        return 0;
    }
  }
  return 0;
}

// Calls a generic function with a zero of the C++ type that a dtype code names. The function
// returns NULL or an error message.
template <typename Function>
const char* dispatch_dtype(int32_t dtype, Function&& function) {
  switch (dtype) {
    case CYXLA_NATIVE_F32:
      return function(float{});
    case CYXLA_NATIVE_F64:
      return function(double{});
    case CYXLA_NATIVE_C64:
      return function(std::complex<float>{});
    case CYXLA_NATIVE_C128:
      return function(std::complex<double>{});
    default:
      return "The cyxla linear algebra kernels support only float32, float64, complex64 "
             "and complex128.";
  }
}

// Runs a kernel and converts an exception into an error message, because an exception must
// not pass into the runtime. Eigen only throws `std::bad_alloc`.
template <typename Function>
const char* convert_exceptions(Function&& function) {
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
  try {
    return function();
  } catch (const std::bad_alloc&) {
    return "A cyxla linear algebra kernel could not allocate memory.";
  }
#else
  return function();
#endif
}

template <typename T>
void compute_cholesky(const CyxlaNativeArray& input, CyxlaNativeArray& output) {
  const BatchShape shape = read_batch_shape(input);
  const int64_t size = shape.rows;
  thread_local Eigen::LLT<Matrix<T>, Eigen::Lower> solver;
  for (int64_t batch = 0; batch < shape.count; ++batch) {
    ConstMatrixMap<T> matrix(static_cast<const T*>(input.data) + batch * size * size, size,
                             size);
    MatrixMap<T> factor(static_cast<T*>(output.data) + batch * size * size, size, size);
    solver.compute(matrix);
    if (solver.info() != Eigen::Success) {
      factor.setConstant(create_nan<T>());
      continue;
    }
    factor.setZero();
    factor.template triangularView<Eigen::Lower>() = solver.matrixL();
  }
}

// Solves `a x = b` for `x`, with the triangle of `a` that `lower` names.
template <typename T>
void solve_triangular(const CyxlaNativeArray& triangle, const CyxlaNativeArray& right,
                      CyxlaNativeArray& output, bool lower, bool unit_diagonal) {
  const BatchShape shape = read_batch_shape(triangle);
  const BatchShape right_shape = read_batch_shape(right);
  const int64_t size = shape.rows;
  const int64_t columns = right_shape.columns;
  for (int64_t batch = 0; batch < shape.count; ++batch) {
    ConstMatrixMap<T> matrix(static_cast<const T*>(triangle.data) + batch * size * size, size,
                             size);
    MatrixMap<T> solution(static_cast<T*>(output.data) + batch * size * columns, size,
                          columns);
    solution = ConstMatrixMap<T>(static_cast<const T*>(right.data) + batch * size * columns,
                                 size, columns);
    if (lower && unit_diagonal) {
      matrix.template triangularView<Eigen::UnitLower>().solveInPlace(solution);
    } else if (lower) {
      matrix.template triangularView<Eigen::Lower>().solveInPlace(solution);
    } else if (unit_diagonal) {
      matrix.template triangularView<Eigen::UnitUpper>().solveInPlace(solution);
    } else {
      matrix.template triangularView<Eigen::Upper>().solveInPlace(solution);
    }
  }
}

// Returns the absolute value that LAPACK uses to choose a pivot, |re| + |im|.
template <typename T>
Real<T> measure_pivot(const T& value) {
  return std::abs(Eigen::numext::real(value)) + std::abs(Eigen::numext::imag(value));
}

// Factors `a = p l u` with partial pivoting. A real square matrix uses the Eigen
// blocked algorithm. Eigen has none for other shapes. For complex values, Eigen chooses
// the pivot by the modulus and LAPACK by |re| + |im|, which can choose another row.
// These cases use the LAPACK unblocked algorithm.
// The pivots are the rows that LAPACK swaps, and the permutation is the order of the rows
// of `a` in `l u`, both counted from 0.
template <typename T>
void compute_lu(const CyxlaNativeArray& input, CyxlaNativeArray& factors,
                CyxlaNativeArray& pivots, CyxlaNativeArray& permutation) {
  const BatchShape shape = read_batch_shape(input);
  const int64_t rows = shape.rows;
  const int64_t columns = shape.columns;
  const int64_t smaller = std::min(rows, columns);
  thread_local Eigen::PartialPivLU<Matrix<T>> solver;
  // The original row at each position, and the position of each original row, while the
  // swaps of the pivots are replayed.
  thread_local std::vector<int32_t> row_at;
  thread_local std::vector<int32_t> position_of;
  row_at.resize(static_cast<size_t>(rows));
  position_of.resize(static_cast<size_t>(rows));
  for (int64_t batch = 0; batch < shape.count; ++batch) {
    ConstMatrixMap<T> matrix(static_cast<const T*>(input.data) + batch * rows * columns, rows,
                             columns);
    MatrixMap<T> result(static_cast<T*>(factors.data) + batch * rows * columns, rows, columns);
    int32_t* pivot = static_cast<int32_t*>(pivots.data) + batch * smaller;
    int32_t* order = static_cast<int32_t*>(permutation.data) + batch * rows;
    if (rows == columns && !Eigen::NumTraits<T>::IsComplex) {
      solver.compute(matrix);
      result = solver.matrixLU();
      // Row `i` of `a` is row `indices[i]` of `l u`.
      const auto& indices = solver.permutationP().indices();
      for (int64_t row = 0; row < rows; ++row) {
        order[indices[row]] = static_cast<int32_t>(row);
        row_at[static_cast<size_t>(row)] = static_cast<int32_t>(row);
        position_of[static_cast<size_t>(row)] = static_cast<int32_t>(row);
      }
      // The pivot of each step is the position of the row that the permutation puts there.
      for (int64_t step = 0; step < smaller; ++step) {
        const int32_t wanted = order[step];
        const int32_t source = position_of[static_cast<size_t>(wanted)];
        const int32_t displaced = row_at[static_cast<size_t>(step)];
        pivot[step] = source;
        row_at[static_cast<size_t>(step)] = wanted;
        row_at[static_cast<size_t>(source)] = displaced;
        position_of[static_cast<size_t>(wanted)] = static_cast<int32_t>(step);
        position_of[static_cast<size_t>(displaced)] = source;
      }
      continue;
    }
    result = matrix;
    for (int64_t step = 0; step < smaller; ++step) {
      int64_t best = step;
      for (int64_t row = step + 1; row < rows; ++row) {
        if (measure_pivot(result(row, step)) > measure_pivot(result(best, step))) {
          best = row;
        }
      }
      pivot[step] = static_cast<int32_t>(best);
      if (best != step) {
        result.row(best).swap(result.row(step));
      }
      const T value = result(step, step);
      if (value != T(0)) {
        result.col(step).tail(rows - step - 1) /= value;
      }
      result.bottomRightCorner(rows - step - 1, columns - step - 1).noalias() -=
          result.col(step).tail(rows - step - 1) * result.row(step).tail(columns - step - 1);
    }
    for (int64_t row = 0; row < rows; ++row) {
      order[row] = static_cast<int32_t>(row);
    }
    for (int64_t step = 0; step < smaller; ++step) {
      std::swap(order[step], order[pivot[step]]);
    }
  }
}

// Computes the eigenvalues in ascending order and the eigenvectors of a Hermitian matrix,
// from its lower triangle.
template <typename T>
void compute_eigh(const CyxlaNativeArray& input, CyxlaNativeArray& vectors,
                  CyxlaNativeArray& values) {
  const BatchShape shape = read_batch_shape(input);
  const int64_t size = shape.rows;
  thread_local Eigen::SelfAdjointEigenSolver<Matrix<T>> solver;
  for (int64_t batch = 0; batch < shape.count; ++batch) {
    ConstMatrixMap<T> matrix(static_cast<const T*>(input.data) + batch * size * size, size,
                             size);
    MatrixMap<T> eigenvectors(static_cast<T*>(vectors.data) + batch * size * size, size, size);
    VectorMap<Real<T>> eigenvalues(static_cast<Real<T>*>(values.data) + batch * size, size);
    solver.compute(matrix, Eigen::ComputeEigenvectors);
    if (solver.info() != Eigen::Success) {
      eigenvectors.setConstant(create_nan<T>());
      eigenvalues.setConstant(create_nan<Real<T>>());
      continue;
    }
    eigenvectors = solver.eigenvectors();
    eigenvalues = solver.eigenvalues();
  }
}

// Computes the QR decomposition in the LAPACK compact form: `r` in the upper triangle,
// the Householder vectors below it and their coefficients in `taus`. Eigen reduces `a`
// with the reflections `I - tau v v^H` and LAPACK with their adjoints, so the LAPACK
// coefficients are the complex conjugates of the Eigen coefficients.
template <typename T>
void compute_geqrf(const CyxlaNativeArray& input, CyxlaNativeArray& output,
                   CyxlaNativeArray& taus) {
  const BatchShape shape = read_batch_shape(input);
  const int64_t rows = shape.rows;
  const int64_t columns = shape.columns;
  const int64_t smaller = std::min(rows, columns);
  thread_local Eigen::HouseholderQR<Matrix<T>> solver;
  for (int64_t batch = 0; batch < shape.count; ++batch) {
    solver.compute(ConstMatrixMap<T>(
        static_cast<const T*>(input.data) + batch * rows * columns, rows, columns));
    MatrixMap<T>(static_cast<T*>(output.data) + batch * rows * columns, rows, columns) =
        solver.matrixQR();
    VectorMap<T>(static_cast<T*>(taus.data) + batch * smaller, smaller) =
        solver.hCoeffs().conjugate();
  }
}

// Computes the first columns of the product of the Householder reflections `I - tau v v^H`
// that `geqrf` returns.
template <typename T>
void compute_householder_product(const CyxlaNativeArray& vectors, const CyxlaNativeArray& taus,
                                 CyxlaNativeArray& output) {
  const BatchShape shape = read_batch_shape(vectors);
  const int64_t rows = shape.rows;
  const int64_t columns = shape.columns;
  const int64_t reflection_count = taus.dimensions[taus.rank - 1];
  thread_local Vector<T> workspace;
  workspace.resize(columns);
  for (int64_t batch = 0; batch < shape.count; ++batch) {
    ConstMatrixMap<T> reflections(static_cast<const T*>(vectors.data) + batch * rows * columns,
                                  rows, columns);
    const T* coefficients = static_cast<const T*>(taus.data) + batch * reflection_count;
    MatrixMap<T> product(static_cast<T*>(output.data) + batch * rows * columns, rows, columns);
    product.setIdentity();
    for (int64_t step = reflection_count - 1; step >= 0; --step) {
      product.bottomRightCorner(rows - step, columns - step)
          .applyHouseholderOnTheLeft(reflections.col(step).tail(rows - step - 1),
                                     coefficients[step], workspace.data());
    }
  }
}

// Computes the singular values in descending order, and the singular vectors if
// `compute_uv` is set. The second result is `u` and the third is the adjoint of `v`.
template <typename T>
void compute_svd(const CyxlaNativeArray& input, CyxlaNativeArray* results, bool full_matrices,
                 bool compute_uv) {
  const BatchShape shape = read_batch_shape(input);
  const int64_t rows = shape.rows;
  const int64_t columns = shape.columns;
  const int64_t smaller = std::min(rows, columns);
  const int64_t left_columns = full_matrices ? rows : smaller;
  const int64_t right_rows = full_matrices ? columns : smaller;
  unsigned int options = 0;
  if (compute_uv) {
    options = full_matrices ? (Eigen::ComputeFullU | Eigen::ComputeFullV)
                            : (Eigen::ComputeThinU | Eigen::ComputeThinV);
  }
  if (smaller == 0) {
    // `BDCSVD` can crash for a matrix without elements. Such a matrix has no
    // singular values, and the full factors are identity matrices, as in LAPACK.
    for (int64_t batch = 0; compute_uv && batch < shape.count; ++batch) {
      MatrixMap<T>(static_cast<T*>(results[1].data) + batch * rows * left_columns, rows,
                   left_columns)
          .setIdentity();
      MatrixMap<T>(static_cast<T*>(results[2].data) + batch * right_rows * columns, right_rows,
                   columns)
          .setIdentity();
    }
    return;
  }
  thread_local Eigen::BDCSVD<Matrix<T>> solver;
  // `BDCSVD::compute` takes a plain matrix, so the input is copied into one.
  thread_local Matrix<T> matrix;
  for (int64_t batch = 0; batch < shape.count; ++batch) {
    matrix = ConstMatrixMap<T>(static_cast<const T*>(input.data) + batch * rows * columns,
                               rows, columns);
    VectorMap<Real<T>> values(static_cast<Real<T>*>(results[0].data) + batch * smaller,
                              smaller);
    solver.compute(matrix, options);
    const bool failed = solver.info() != Eigen::Success;
    if (failed) {
      values.setConstant(create_nan<Real<T>>());
    } else {
      values = solver.singularValues();
    }
    if (!compute_uv) {
      continue;
    }
    MatrixMap<T> left(static_cast<T*>(results[1].data) + batch * rows * left_columns, rows,
                      left_columns);
    MatrixMap<T> right(static_cast<T*>(results[2].data) + batch * right_rows * columns,
                       right_rows, columns);
    if (failed) {
      left.setConstant(create_nan<T>());
      right.setConstant(create_nan<T>());
    } else {
      left = solver.matrixU();
      right = solver.matrixV().adjoint();
    }
  }
}

const char* const count_error =
    "A cyxla linear algebra kernel received the wrong number of arguments or results.";

const char* run_cholesky_kernel(void*, int64_t argument_count,
                                const CyxlaNativeArray* arguments, int64_t result_count,
                                CyxlaNativeArray* results, int64_t,
                                const CyxlaNativeAttribute*) {
  if (argument_count != 1 || result_count != 1) {
    return count_error;
  }
  return convert_exceptions([&] {
    return dispatch_dtype(arguments[0].dtype, [&](auto zero) -> const char* {
      compute_cholesky<decltype(zero)>(arguments[0], results[0]);
      return nullptr;
    });
  });
}

const char* run_triangular_solve_kernel(void*, int64_t argument_count,
                                        const CyxlaNativeArray* arguments,
                                        int64_t result_count, CyxlaNativeArray* results,
                                        int64_t attribute_count,
                                        const CyxlaNativeAttribute* attributes) {
  if (argument_count != 2 || result_count != 1) {
    return count_error;
  }
  const bool lower = read_integer_attribute(attributes, attribute_count, "lower") != 0;
  const bool unit_diagonal =
      read_integer_attribute(attributes, attribute_count, "unit_diagonal") != 0;
  return convert_exceptions([&] {
    return dispatch_dtype(arguments[0].dtype, [&](auto zero) -> const char* {
      solve_triangular<decltype(zero)>(arguments[0], arguments[1], results[0], lower,
                                       unit_diagonal);
      return nullptr;
    });
  });
}

const char* run_lu_kernel(void*, int64_t argument_count, const CyxlaNativeArray* arguments,
                          int64_t result_count, CyxlaNativeArray* results, int64_t,
                          const CyxlaNativeAttribute*) {
  if (argument_count != 1 || result_count != 3) {
    return count_error;
  }
  return convert_exceptions([&] {
    return dispatch_dtype(arguments[0].dtype, [&](auto zero) -> const char* {
      compute_lu<decltype(zero)>(arguments[0], results[0], results[1], results[2]);
      return nullptr;
    });
  });
}

const char* run_eigh_kernel(void*, int64_t argument_count, const CyxlaNativeArray* arguments,
                            int64_t result_count, CyxlaNativeArray* results, int64_t,
                            const CyxlaNativeAttribute*) {
  if (argument_count != 1 || result_count != 2) {
    return count_error;
  }
  return convert_exceptions([&] {
    return dispatch_dtype(arguments[0].dtype, [&](auto zero) -> const char* {
      compute_eigh<decltype(zero)>(arguments[0], results[0], results[1]);
      return nullptr;
    });
  });
}

const char* run_geqrf_kernel(void*, int64_t argument_count, const CyxlaNativeArray* arguments,
                             int64_t result_count, CyxlaNativeArray* results, int64_t,
                             const CyxlaNativeAttribute*) {
  if (argument_count != 1 || result_count != 2) {
    return count_error;
  }
  return convert_exceptions([&] {
    return dispatch_dtype(arguments[0].dtype, [&](auto zero) -> const char* {
      compute_geqrf<decltype(zero)>(arguments[0], results[0], results[1]);
      return nullptr;
    });
  });
}

const char* run_householder_product_kernel(void*, int64_t argument_count,
                                           const CyxlaNativeArray* arguments,
                                           int64_t result_count, CyxlaNativeArray* results,
                                           int64_t, const CyxlaNativeAttribute*) {
  if (argument_count != 2 || result_count != 1) {
    return count_error;
  }
  return convert_exceptions([&] {
    return dispatch_dtype(arguments[0].dtype, [&](auto zero) -> const char* {
      compute_householder_product<decltype(zero)>(arguments[0], arguments[1], results[0]);
      return nullptr;
    });
  });
}

const char* run_svd_kernel(void*, int64_t argument_count, const CyxlaNativeArray* arguments,
                           int64_t result_count, CyxlaNativeArray* results,
                           int64_t attribute_count, const CyxlaNativeAttribute* attributes) {
  const bool compute_uv =
      read_integer_attribute(attributes, attribute_count, "compute_uv") != 0;
  if (argument_count != 1 || result_count != (compute_uv ? 3 : 1)) {
    return count_error;
  }
  const bool full_matrices =
      read_integer_attribute(attributes, attribute_count, "full_matrices") != 0;
  return convert_exceptions([&] {
    return dispatch_dtype(arguments[0].dtype, [&](auto zero) -> const char* {
      compute_svd<decltype(zero)>(arguments[0], results, full_matrices, compute_uv);
      return nullptr;
    });
  });
}

}  // namespace

extern "C" {

const CyxlaLinalgKernel cyxla_linalg_kernels[] = {
    {"cyxla.linalg.cholesky", run_cholesky_kernel},
    {"cyxla.linalg.triangular_solve", run_triangular_solve_kernel},
    {"cyxla.linalg.lu", run_lu_kernel},
    {"cyxla.linalg.eigh", run_eigh_kernel},
    {"cyxla.linalg.geqrf", run_geqrf_kernel},
    {"cyxla.linalg.householder_product", run_householder_product_kernel},
    {"cyxla.linalg.svd", run_svd_kernel},
};

const int cyxla_linalg_kernel_count =
    static_cast<int>(sizeof(cyxla_linalg_kernels) / sizeof(cyxla_linalg_kernels[0]));
}
