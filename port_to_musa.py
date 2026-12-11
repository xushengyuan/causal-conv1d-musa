#!/usr/bin/env python3
"""Port causal-conv1d's CUDA sources to MUSA sources.

Uses ``torch_musa.utils.simple_porting.SimplePorting`` (the library behind
``python -m torch_musa.utils.simple_porting``) to translate ``csrc/`` into
``csrc_musa/``:

* ``*.cu``  -> ``*.mu``
* ``*.cuh`` -> ``*.muh``
* CUDA runtime API names are renamed (``cudaStream_t`` -> ``musaStream_t`` ...)
* ``cuda_fp16.h`` / ``cuda_bf16.h`` are redirected to their MUSA counterparts

The rules below cover the PyTorch-specific bits that the default mapping does
not know about (``c10/cuda/*`` headers, ``at::cuda::`` guards/streams and the
``Tensor::is_cuda()`` checks).
"""

import os

from torch_musa.utils.simple_porting import SimplePorting

ROOT = os.path.dirname(os.path.abspath(__file__))
CSRC_DIR = os.path.join(ROOT, "csrc")
CSRC_MUSA_DIR = os.path.join(ROOT, "csrc_musa")

# MUSA's CUB headers use placement new in device code. nvcc pulls the device
# overloads from clang's ``cuda_wrappers/new``, but that wrapper is gated on a
# ``__device__`` macro which MUSA's clang does not define, so the overloads are
# never emitted and cub fails to compile. Provide them explicitly.
MUSA_COMPAT_HEADER = """\
#pragma once

#include <new>

__device__ inline void* operator new(__SIZE_TYPE__, void* __p) noexcept { return __p; }
__device__ inline void operator delete(void*, void*) noexcept {}
__device__ inline void* operator new[](__SIZE_TYPE__, void* __p) noexcept { return __p; }
__device__ inline void operator delete[](void*, void*) noexcept {}
"""
MUSA_COMPAT_HEADER_NAME = "musa_placement_new.h"

# Correctness fixes applied to the generated MUSA binding. The channel-last
# backward kernel assumes ``dfinal_states`` is channel-contiguous
# (stride(1) == 1), but autograd hands us a plain contiguous tensor when the
# final states participate in the loss. Without this, ``dx`` is read with the
# wrong memory layout.
CPP_PATCHES = [
    (
        """        CHECK_SHAPE(dfinal_states, batch_size, dim, width - 1);
        params.dfinal_states_ptr = dfinal_states.data_ptr();""",
        """        CHECK_SHAPE(dfinal_states, batch_size, dim, width - 1);
        if (dfinal_states.stride(1) != 1) {
            dfinal_states = dfinal_states.transpose(-1, -2).contiguous().transpose(-1, -2);
        }
        params.dfinal_states_ptr = dfinal_states.data_ptr();""",
    ),
]



# Keys are matched in the raw source text; SimplePorting sorts them by length so
# the more specific rules are applied first.
MAPPING_RULES = {
    # PyTorch CUDA headers -> torch_musa counterparts
    "#include <c10/cuda/CUDAGuard.h>": "#include <torch_musa/csrc/core/MUSAGuard.h>",
    "#include <c10/cuda/CUDAStream.h>": "#include <torch_musa/csrc/core/MUSAStream.h>",
    "#include <c10/cuda/CUDAException.h>": "#include <torch_musa/csrc/core/MUSAException.h>",
    # at::cuda::* -> c10::musa::*
    "at::cuda::getCurrentCUDAStream": "c10::musa::getCurrentMUSAStream",
    "at::cuda::CUDAGuard": "c10::musa::MUSAGuard",
    # Kernel launch checking macros
    "C10_CUDA_KERNEL_LAUNCH_CHECK": "C10_MUSA_KERNEL_LAUNCH_CHECK",
    "C10_CUDA_CHECK": "C10_MUSA_CHECK",
    # Device predicates: tensors live on the "musa" device type
    "is_cuda()": "is_musa()",
}


def port(verbose: bool = True) -> str:
    """(Re)generate ``csrc_musa/`` from ``csrc/``. Returns the output dir."""
    if verbose:
        print(f"[port_to_musa] {CSRC_DIR} -> {CSRC_MUSA_DIR}")
    SimplePorting(cuda_dir_path=CSRC_DIR, mapping_rule=dict(MAPPING_RULES)).run()

    # Drop in the placement-new compatibility header and make every .mu file
    # include it before cub (or any other header) gets pulled in.
    compat_path = os.path.join(CSRC_MUSA_DIR, MUSA_COMPAT_HEADER_NAME)
    with open(compat_path, "w", encoding="utf-8") as f:
        f.write(MUSA_COMPAT_HEADER)

    include_line = f'#include "{MUSA_COMPAT_HEADER_NAME}"\n'
    for name in sorted(os.listdir(CSRC_MUSA_DIR)):
        if not name.endswith(".mu"):
            continue
        path = os.path.join(CSRC_MUSA_DIR, name)
        with open(path, "r", encoding="utf-8") as f:
            source = f.read()
        if include_line not in source:
            with open(path, "w", encoding="utf-8") as f:
                f.write(include_line + source)

    patch_generated_cpp()
    return CSRC_MUSA_DIR


def patch_generated_cpp() -> None:
    """Apply correctness fixes to the generated C++ binding."""
    path = os.path.join(CSRC_MUSA_DIR, "causal_conv1d.cpp")
    with open(path, "r", encoding="utf-8") as f:
        source = f.read()
    for old, new in CPP_PATCHES:
        if old not in source:
            raise RuntimeError(f"port_to_musa: patch target not found in {path}:\n{old}")
        source = source.replace(old, new, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(source)


if __name__ == "__main__":
    port()
