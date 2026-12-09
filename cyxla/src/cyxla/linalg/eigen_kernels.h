/* The linear algebra kernels of cyxla, which are native functions that use Eigen.
 *
 * `lower(linalg="eigen")` lowers the linear algebra primitives of JAX to calls of these
 * functions, and the module `cyxla._native` registers them when it is imported. Each entry
 * of `cyxla_linalg_kernels` has the name that programs call and the function. The header is
 * C, so that Cython can declare the table.
 */
#ifndef CYXLA_LINALG_EIGEN_KERNELS_H_
#define CYXLA_LINALG_EIGEN_KERNELS_H_

#include "cyxla/native.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CyxlaLinalgKernel {
  const char* name;
  CyxlaNativeFunction function;
} CyxlaLinalgKernel;

extern const CyxlaLinalgKernel cyxla_linalg_kernels[];
extern const int cyxla_linalg_kernel_count;

#ifdef __cplusplus
}
#endif

#endif /* CYXLA_LINALG_EIGEN_KERNELS_H_ */
