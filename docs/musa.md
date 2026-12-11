# 在摩尔线程 MUSA 上安装 causal-conv1d

本文说明如何把本仓库（上游面向 NVIDIA CUDA / AMD ROCm）迁移到**摩尔线程 MUSA**
平台，并安装到已有的 PyTorch-MUSA 环境中。

> English summary: run `bash build_musa.sh` inside your torch_musa conda
> environment. The script ports `csrc/` to `csrc_musa/`, builds the
> `causal_conv1d_cuda` extension with `mcc`, and installs the wheel. See
> [README](../README.md#musa-support-moore-threads-gpus) for the short version.

---

## 1. 适用环境

本仓库在下列环境中完成验证：

| 项目 | 版本 |
| --- | --- |
| MUSA SDK / `mcc` | 5.2.0（默认安装在 `/usr/local/musa`） |
| PyTorch | `2.13.0.post1+musa5.2.0` |
| `torch_musa` | `2.13.0.post1+musa5.2.0` |
| GPU | MTT S5000（`mp_31`） |
| Python | 3.12 |

检查当前环境是否可用：

```bash
python -c "import torch, torch_musa; print(torch.__version__, torch.musa.is_available(), torch.musa.get_arch_list())"
mcc --version
```

`torch.musa.get_arch_list()` 返回的架构号（如 `['31']`）就是后面要用的
`TORCH_MUSA_ARCH_LIST`。

## 2. 使用的工具链

| 工具 | 作用 |
| --- | --- |
| `torch_musa.utils.simple_porting`（即 `musify`） | 把 CUDA 源码逐行翻译为 MUSA 源码：`*.cu → *.mu`、`*.cuh → *.muh`、`cuda* → musa*` |
| `mcc` | MUSA 编译器，行为接近 clang 的 CUDA 模式，但有若干差异（见第 6 节） |
| `torch_musa.utils.musa_extension.MUSAExtension` | 等价于 `CUDAExtension` 的扩展构建入口，自动补上 MUSA 头文件、库和 `--offload-arch=mp_XX` |

## 3. 新增文件

| 文件 | 作用 |
| --- | --- |
| `port_to_musa.py` | 调用 `SimplePorting` 由 `csrc/` 生成 `csrc_musa/`，补充 PyTorch 专属映射、placement-new 兼容头与一处正确性补丁 |
| `setup_musa.py` | 基于 `MUSAExtension` + `BuildExtension` 构建 `causal_conv1d_cuda` |
| `build_musa.sh` | 一键构建并安装 |
| `docs/musa.md` | 本文档 |

上游的 `csrc/`、`setup.py` 不做任何修改，CUDA / ROCm 构建路径保持可用；
`csrc_musa/` 是生成产物，已在 `.gitignore` 中忽略。

## 4. 快速开始

```bash
git clone https://github.com/xushengyuan/causal-conv1d-musa.git
cd causal-conv1d-musa
bash build_musa.sh
```

脚本会依次完成：激活 conda 环境 → 设置编译器路径 → 生成 `csrc_musa/` →
编译 wheel 到 `dist_musa/` → `pip install`。

可选环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CONDA_ENV` | `pytorch` | 要激活的 conda 环境名；设为空则使用当前已激活环境 |
| `TORCH_MUSA_ARCH_LIST` | 自动探测 | 目标架构，如 `31`（MTT S5000） |
| `MAX_JOBS` | CPU 核数 | 并行编译任务数 |

## 5. 手动构建

```bash
conda activate pytorch

# 关键：mcc 自带的 clang 无法正确选择系统的 C++ 标准库头文件，
# 需要显式指向 gcc-11（细节见第 6.1 节）。
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11:/usr/include/c++/11/backward
export LIBRARY_PATH=/usr/lib/gcc/x86_64-linux-gnu/11

# MTT S5000 为 mp_31；不设置时由 torch.musa.get_arch_list() 自动探测。
export TORCH_MUSA_ARCH_LIST=31

python setup_musa.py bdist_wheel -d dist_musa
pip install --no-deps --force-reinstall dist_musa/*.whl
```

> `--no-deps` 用于避免 pip 重新解析 `torch`，否则可能从公共源安装 CPU 版
> PyTorch 覆盖掉你的 MUSA 版本。

安装后 `import causal_conv1d` 与 `import causal_conv1d_cuda` 均可用，扩展名与上游
一致，因此模型代码无需修改。

## 6. 迁移要点

### 6.1 自动映射

`SimplePorting` 自带的映射表（`torch_musa/utils/mapping`）已覆盖：

- `cudaStream_t`、`cudaFuncSetAttribute`、
  `cudaFuncAttributeMaxDynamicSharedMemorySize` 等运行时 API；
- `cuda_fp16.h → musa_fp16.h`、`cuda_bf16.h → musa_bf16.h`；
- `C10_CUDA_CHECK → C10_MUSA_CHECK`、`C10_CUDA_KERNEL_LAUNCH_CHECK →
  C10_MUSA_KERNEL_LAUNCH_CHECK`、`__CUDA_ARCH__ → __MUSA_ARCH__` 等。

### 6.2 需要额外补充的映射

PyTorch 的 CUDA 头文件与命名空间不在默认映射表中，`port_to_musa.py` 额外补充：

```python
MAPPING_RULES = {
    "#include <c10/cuda/CUDAGuard.h>":     "#include <torch_musa/csrc/core/MUSAGuard.h>",
    "#include <c10/cuda/CUDAStream.h>":    "#include <torch_musa/csrc/core/MUSAStream.h>",
    "#include <c10/cuda/CUDAException.h>": "#include <torch_musa/csrc/core/MUSAException.h>",
    "at::cuda::getCurrentCUDAStream":      "c10::musa::getCurrentMUSAStream",
    "at::cuda::CUDAGuard":                 "c10::musa::MUSAGuard",
    "C10_CUDA_KERNEL_LAUNCH_CHECK":        "C10_MUSA_KERNEL_LAUNCH_CHECK",
    "C10_CUDA_CHECK":                      "C10_MUSA_CHECK",
    "is_cuda()":                           "is_musa()",
}
```

其中 `is_cuda() → is_musa()` 是必须的：MUSA 张量的设备类型是 `musa`，上游
C++ 绑定里的 `TORCH_CHECK(x.is_cuda())` 在 MUSA 上会直接断言失败。

### 6.3 设备端 placement new（CUB 兼容）

MUSA SDK 自带的 `cub` 在设备代码中使用 placement new。clang 的
`cuda_wrappers/new` 通过 `#if !defined(__device__)` 判断是否启用设备端重载，
而 MUSA 的 clang 并没有把 `__device__` 定义成宏，于是 CUB 报：

```text
error: no matching 'operator new' function for non-allocation placement new expression; include <new>
```

`port_to_musa.py` 会生成 `csrc_musa/musa_placement_new.h`：

```cpp
#pragma once

#include <new>

__device__ inline void* operator new(__SIZE_TYPE__, void* __p) noexcept { return __p; }
__device__ inline void operator delete(void*, void*) noexcept {}
__device__ inline void* operator new[](__SIZE_TYPE__, void* __p) noexcept { return __p; }
__device__ inline void operator delete[](void*, void*) noexcept {}
```

并把它插入到每个 `.mu` 文件的第一行（先于 CUB 头文件被包含）。

### 6.4 反向 kernel 的布局补丁

channel-last 反向内核假定 `dfinal_states` 的 channel 步幅为 1
（`stride(1) == 1`）；但 `return_final_states` 参与损失时，autograd 传入的是普通
连续张量（`stride = (512, 2, 1)`），导致 `dx` 按错误布局读取。迁移脚本会在生成的
`causal_conv1d.cpp` 中插入：

```cpp
if (dfinal_states.stride(1) != 1) {
    dfinal_states = dfinal_states.transpose(-1, -2).contiguous().transpose(-1, -2);
}
```

该问题在 CPU 参考实现上不可见，只有和 GPU kernel 对比时才会暴露，因此保留为
自动补丁而不是手工修改。

## 7. mcc 相关注意事项

### 7.1 标准库头文件（`cmath` not found）

`mcc` 内置 clang 14 在搜索 `c++` 目录时可能选中不完整的 gcc-12 树，报：

```text
fatal error: 'cmath' file not found
```

先确认系统里哪些 gcc 版本带有完整 C++ 头文件与 `libstdc++.so`：

```bash
ls /usr/lib/gcc/x86_64-linux-gnu/                 # 11  12
ls /usr/lib/gcc/x86_64-linux-gnu/11/libstdc++.so  # 应指向真实文件
```

然后指向可用的那一份（`build_musa.sh` 已默认使用 gcc-11）：

```bash
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/x86_64-linux-gnu/c++/11:/usr/include/c++/11/backward
export LIBRARY_PATH=/usr/lib/gcc/x86_64-linux-gnu/11
```

### 7.2 架构参数

`MUSAExtension` 会自动追加 `--offload-arch=mp_<arch>`。未设置
`TORCH_MUSA_ARCH_LIST` 时，它会枚举所有可见 GPU 并在编译前校验架构号，
多卡且型号不同的机器上建议显式指定以避免编译多余架构。

### 7.3 ninja 并行编译

`BuildExtension` 使用 ninja 并行编译，默认任务数为 CPU 核数。内存较小的机器
可设置 `MAX_JOBS=8` 之类降低并发，避免 OOM。

## 8. 验证

最小用例：

```python
import torch, torch_musa
import torch.nn.functional as F
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update

torch.manual_seed(0)
dev, dt = "musa", torch.float16
batch, dim, seqlen, width = 2, 128, 256, 4

x = torch.randn(batch, dim, seqlen, device=dev, dtype=dt)
w = torch.randn(dim, width, device=dev, dtype=dt) * 0.1
b = torch.randn(dim, device=dev, dtype=dt) * 0.1

out = causal_conv1d_fn(x, w, b, activation="silu")
torch.musa.synchronize()

# 与 CPU float32 参考对比
ref = F.conv1d(x.float().cpu(), w.float().cpu().unsqueeze(1),
               b.float().cpu(), padding=width - 1, groups=dim)[..., :seqlen]
ref = ref * torch.sigmoid(ref)
diff = (out.float().cpu() - ref).abs()
print("max|diff| =", diff.max().item())   # fp16 约 2e-4 量级

# 反向
x2 = x.clone().requires_grad_(True)
w2 = w.clone().requires_grad_(True)
b2 = b.clone().requires_grad_(True)
causal_conv1d_fn(x2, w2, b2, activation="silu").float().sum().backward()
torch.musa.synchronize()
print("grads finite:", all(torch.isfinite(g).all().item() for g in (x2.grad, w2.grad, b2.grad)))
```

仓库自带测试默认使用 `cuda` 设备，在纯 MUSA 机器上需要修改 `device` 变量或使用
上面的用例：

```bash
pip install pytest einops
pytest tests/test_causal_conv1d.py -q
```

### 已完成的覆盖验证

在 MTT S5000 上，以下组合的前向 / 反向 / update 均与参考实现对齐
（共 1872 组，0 失败）：

- dtype：`float32`、`float16`、`bfloat16`
- kernel width：`2`、`3`、`4`
- seqlen：`1, 8, 128, 129, 1024`
- 布局：channel-first、channel-last
- `initial_states`、`return_final_states`
- `causal_conv1d_update` 的 `cache_seqlens`、`conv_state_indices` 路径

## 9. 已知限制

- `causal_conv1d_varlen.py` 中的 Triton 变长实现使用了
  `torch.cuda.device(...)`，当前 `torch_musa` 构建不提供该接口；核心的
  `causal_conv1d_fn` / `causal_conv1d_update`（C++ 扩展路径）不受影响。
- 迁移是文本级替换：如果上游新增了 torch CUDA 专属头文件或 API，需要在
  `port_to_musa.py` 的 `MAPPING_RULES` 中补充规则。
- 升级上游版本后，重新执行 `bash build_musa.sh` 即可重新生成并编译。

## 10. 与上游同步

本 fork 的 remote 约定：`origin` 指向 fork，`upstream` 指向上游原始仓库。

```bash
# 首次配置（克隆自本 fork 时 origin 已正确）
git remote add upstream https://github.com/Dao-AILab/causal-conv1d.git

# 同步上游
git fetch upstream
git merge upstream/main          # 解决冲突：优先保留 MUSA 相关新增文件
bash build_musa.sh               # 重新生成 csrc_musa/ 并验证
```

`port_to_musa.py` 中的 `CPP_PATCHES` 若因上游源码变动而匹配不到，会直接抛错
（`patch target not found`），这是有意的：避免补丁静默失效导致结果错误。
此时按新的源码调整补丁字符串即可。
