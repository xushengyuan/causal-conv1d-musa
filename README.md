# Causal depthwise conv1d in CUDA / MUSA with a PyTorch interface

> **MUSA fork** — this repository is a fork of
> [Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) that adds
> support for **Moore Threads MUSA** GPUs.
>
> The upstream CUDA and ROCm code paths are kept intact (`csrc/`, `setup.py`), so
> the fork is a drop-in replacement: on NVIDIA/AMD it builds exactly like
> upstream, and on MUSA it builds through a separate, non-invasive port.
>
> 这是 [`Dao-AILab/causal-conv1d`](https://github.com/Dao-AILab/causal-conv1d) 的
> **MUSA（摩尔线程）分支**。上游 CUDA / ROCm 代码路径未改动，另提供独立的 MUSA
> 构建路径。详细中文说明见 [docs/musa.md](docs/musa.md)。

## MUSA support (Moore Threads GPUs)

`causal_conv1d` runs on MUSA by translating the CUDA sources to MUSA sources and
building them with `mcc` through `torch_musa`'s `MUSAExtension`. The Python API is
identical to upstream — `import causal_conv1d` and the extension name
`causal_conv1d_cuda` are unchanged, so existing model code needs no modification.

### Verified environment

| Item | Version |
| --- | --- |
| MUSA SDK / `mcc` | 5.2.0 (`/usr/local/musa`) |
| PyTorch | `2.13.0.post1+musa5.2.0` |
| `torch_musa` | `2.13.0.post1+musa5.2.0` |
| Verified GPU | MTT S5000 (`mp_31`) |
| Python | 3.12 |

Other MUSA SDK / `torch_musa` versions should work; only the arch flag
(`mp_XX`) and the `torch_musa` include layout need to match your installation.

### Install (MUSA)

Activate the Python environment that has the MUSA build of PyTorch, then run:

```bash
git clone https://github.com/xushengyuan/causal-conv1d-musa.git
cd causal-conv1d-musa
bash build_musa.sh
```

`build_musa.sh` activates the conda environment (default `pytorch`, override with
`CONDA_ENV=...`), fixes up the compiler paths, builds a wheel into `dist_musa/`
and installs it. The equivalent manual steps:

```bash
conda activate pytorch

# mcc's bundled clang picks an incomplete gcc-12 tree; point it at gcc-11.
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11:/usr/include/c++/11/backward
export LIBRARY_PATH=/usr/lib/gcc/x86_64-linux-gnu/11

# e.g. MTT S5000 -> mp_31. Omit to auto-detect via torch.musa.get_arch_list().
export TORCH_MUSA_ARCH_LIST=31

python setup_musa.py bdist_wheel -d dist_musa
pip install --no-deps --force-reinstall dist_musa/*.whl
```

> The two environment variables above work around an `mcc` toolchain issue on
> hosts that ship both gcc-11 and gcc-12 (`fatal error: 'cmath' file not found`).
> See [docs/musa.md](docs/musa.md) for alternative fixes.

### Verify

```python
import torch, torch_musa
from causal_conv1d import causal_conv1d_fn

torch.manual_seed(0)
x = torch.randn(2, 128, 256, device="musa", dtype=torch.float16)
w = torch.randn(128, 4, device="musa", dtype=torch.float16) * 0.1
b = torch.randn(128, device="musa", dtype=torch.float16) * 0.1

out = causal_conv1d_fn(x, w, b, activation="silu")   # (2, 128, 256) on musa
print(out.shape, out.dtype, out.device, bool(torch.isfinite(out).all()))
```

Verified on MTT S5000 across `float32 / float16 / bfloat16`, `width = 2/3/4`,
`seqlen = 1…1024`, channel-first / channel-last, `initial_states`,
`return_final_states` and `cache_seqlens` — forward, backward and update,
1872 combinations compared against the PyTorch reference, all passing.

### How the port works

| File | Purpose |
| --- | --- |
| `port_to_musa.py` | Translates `csrc/` → `csrc_musa/` with `torch_musa.utils.simple_porting` (`musify`), then applies PyTorch-specific mappings and small compatibility / correctness patches |
| `setup_musa.py` | Builds the `causal_conv1d_cuda` extension via `MUSAExtension` + `BuildExtension` |
| `build_musa.sh` | One-shot build + install script |
| `docs/musa.md` | Detailed (Chinese) migration and troubleshooting guide |

`csrc_musa/` is a generated build artifact (git-ignored). It is regenerated on
every build, so re-running the build after an upstream update re-ports the code
automatically.

### Known limitations

- `causal_conv1d_varlen.py` (the Triton-based variable-length helper) uses
  `torch.cuda.device(...)`, which this `torch_musa` build does not provide. The
  core `causal_conv1d_fn` / `causal_conv1d_update` paths are unaffected.
- The translation is textual: if upstream introduces new CUDA-only PyTorch
  headers or APIs, extend `MAPPING_RULES` in `port_to_musa.py`.

---

## Features

- Support fp32, fp16, bf16.
- Kernel size 2, 3, 4.

## How to use

```python
from causal_conv1d import causal_conv1d_fn
```

```python
def causal_conv1d_fn(x, weight, bias=None, activation=None):
    """
    x: (batch, dim, seqlen)
    weight: (dim, width)
    bias: (dim,)
    activation: either None or "silu" or "swish"

    out: (batch, dim, seqlen)
    """
```

Equivalent to:
```python
import torch.nn.functional as F

F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)[..., :seqlen]
```

## Installation (CUDA / ROCm)

Requirements: `torch`, `packaging`, `ninja`, and a CUDA 11.6+ or ROCm 6.0+
toolchain.

```bash
# Build from source (NVIDIA CUDA or AMD ROCm)
CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install .
```

Relevant environment variables:

| Variable | Meaning |
| --- | --- |
| `CAUSAL_CONV1D_FORCE_BUILD=TRUE` | Always build locally instead of fetching a prebuilt wheel |
| `CAUSAL_CONV1D_SKIP_CUDA_BUILD=TRUE` | Skip compilation (used when packaging the sdist) |
| `CAUSAL_CONV1D_FORCE_CXX11_ABI=TRUE` | Force the C++11 ABI to match the installed PyTorch |
| `CAUSAL_CONV1D_DETERMINISTIC=1` | Force deterministic backward kernels |
| `HIP_ARCHITECTURES` | Override the ROCm offload arch (default: `native`) |

## Additional Prerequisites for AMD cards

### Patching ROCm

If you are on ROCm 6.0, run the following steps to avoid errors during
compilation. This is not required for ROCm 6.1 onwards.

1. Locate your ROCm installation directory. This is typically found at
   `/opt/rocm/`, but may vary depending on your installation.

2. Apply the Patch. Run with `sudo` in case you encounter permission issues.
   ```bash
   patch /opt/rocm/include/hip/amd_detail/amd_hip_bf16.h < rocm_patch/rocm6_0.patch
   ```

## Tests

```bash
pip install pytest einops
pytest tests/test_causal_conv1d.py -q
```

The tests default to `cuda`; on a MUSA-only machine, use the verification snippet
above or change the `device` argument in the test file.

## License

BSD-3-Clause, following upstream. See [LICENSE](LICENSE) and [AUTHORS](AUTHORS).
