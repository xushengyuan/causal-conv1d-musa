#!/usr/bin/env python3
"""Build/install causal-conv1d for Moore Threads MUSA GPUs.

The CUDA sources are first ported to MUSA with ``port_to_musa.py`` (which uses
``torch_musa``'s SimplePorting), then compiled with ``mcc`` through
``torch_musa.utils.musa_extension.MUSAExtension``.

The easiest way is ``bash build_musa.sh``, which handles the conda env, the
compiler paths and the arch flag. Manual equivalent, inside the torch_musa
environment::

    export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11:/usr/include/c++/11/backward
    export LIBRARY_PATH=/usr/lib/gcc/x86_64-linux-gnu/11
    export TORCH_MUSA_ARCH_LIST=31          # MTT S5000 = mp_31
    python setup_musa.py bdist_wheel -d dist_musa
    pip install --no-deps --force-reinstall dist_musa/*.whl

See ``docs/musa.md`` for details.
"""

import ast
import os
import re
from pathlib import Path

from setuptools import find_packages, setup

from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

from port_to_musa import port

PACKAGE_NAME = "causal_conv1d"
ROOT = os.path.dirname(os.path.abspath(__file__))
CSRC_MUSA_DIR = os.path.join(ROOT, "csrc_musa")

# (Re)generate csrc_musa/ from csrc/ before the build starts.
port()

MUSA_SOURCES = [
    "causal_conv1d.cpp",
    "causal_conv1d_fwd.mu",
    "causal_conv1d_bwd.mu",
    "causal_conv1d_update.mu",
]

extra_compile_args = {
    "cxx": ["-O3", "-std=c++17"],
    "mcc": ["-O3", "-std=c++17"],
}


def get_package_version() -> str:
    with open(Path(ROOT) / "causal_conv1d" / "__init__.py", "r", encoding="utf-8") as f:
        version_match = re.search(r"^__version__\s*=\s*(.*)$", f.read(), re.MULTILINE)
    return str(ast.literal_eval(version_match.group(1)))


with open(Path(ROOT) / "README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()


setup(
    name=PACKAGE_NAME,
    version=get_package_version(),
    packages=find_packages(
        exclude=(
            "build",
            "csrc",
            "csrc_musa",
            "include",
            "tests",
            "dist",
            "docs",
            "benchmarks",
            "causal_conv1d.egg-info",
        )
    ),
    author="Tri Dao",
    author_email="tri@tridao.me",
    description="Causal depthwise conv1d in MUSA, with a PyTorch interface",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Dao-AILab/causal-conv1d",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
        "Operating System :: Unix",
    ],
    ext_modules=[
        MUSAExtension(
            name="causal_conv1d_cuda",
            sources=[os.path.join(CSRC_MUSA_DIR, name) for name in MUSA_SOURCES],
            extra_compile_args=extra_compile_args,
            include_dirs=[CSRC_MUSA_DIR],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
    install_requires=[
        "torch",
        "packaging",
        "ninja",
    ],
)
