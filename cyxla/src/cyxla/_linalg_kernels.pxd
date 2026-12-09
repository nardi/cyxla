"""Declarations of the linear algebra kernels in `linalg/eigen_kernels.cc`.

Only `_native` cimports this file. The declarations are not in `_native.pxd`, because
downstream modules cimport that file, and their builds do not have `eigen_kernels.h`.
"""

from cyxla._native cimport NativeFunction


cdef extern from "eigen_kernels.h" nogil:
    # A kernel and the name that `register_linalg_kernels` registers it under.
    ctypedef struct LinalgKernel "CyxlaLinalgKernel":
        const char* name
        NativeFunction function

    const LinalgKernel* linalg_kernels "cyxla_linalg_kernels"
    const int linalg_kernel_count "cyxla_linalg_kernel_count"
