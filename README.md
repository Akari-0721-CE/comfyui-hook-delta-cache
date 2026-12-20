# hook_delta_cache（实验性 · 非开箱即用）

> ComfyUI 自定义节点包（无 UI 节点，纯后端 monkeypatch）。
> 把 ComfyUI `MaxSpeed` 模式下的「全量合并权重 hook 缓存」换成「orig 常驻 + patch 参数 + 切换时 GPU 重算」的 delta 方案，专治多 hook-LoRA 切换时的 PCIe 往返耗时。
>
> **状态：实验性、与 ComfyUI 内部实现强耦合。** 仅在 stock ComfyUI v0.45.2 实测通过；升级 ComfyUI 后可能失效（但设计为安全回退，不会破坏出图）。不保证开箱即用。

## 实测效果（2026-11-29，12GB VRAM，Windows）

| 场景 | stock | hook_delta_cache | 变化 |
|---|---|---|---|
| 1152×1728 / 12 步（3 hook 组，2×CreateHookLora） | 4.71–5.43 s/步 | 1.51–1.63 s/步 | −70% |
| 1728×2592 / 8 步（S2 高分辨率） | 7.01 s/步 | 3.41 s/步 | −52% |
| 整链 q1（S0→S2，MOSS 底图 + 多段） | 655.4 s | 388.0 s | −40.7% |

画质对拍：同 seed stock vs delta，PSNR 33.20（1152×1728）/ 48.44（1728×2592），PSNR 38.81（整链最终图）。数学路径与 stock 相同（`calculate_weight` + 同 per-key seed 的 `stochastic_rounding`），仅最终加法最多差 1 ulp fp16。

## 原理

`MaxSpeed` 会为每个 hook 组缓存一份**完整合并权重**（~1.5 GB fp16/组，多组时要复制多份）。12GB 卡装不下后 `MemoryCounter` 把大部分缓存 offload 到 CPU，每次组切换都要经 PCIe 往返 ~1.5 GB，单步 3 次切换就是 ~4–5 秒纯等待（`hook_profile` 实测：`patch_cached_hook` 2.15 ms/层 × ~800 层 × 3 次/步）。

本补丁改为：

1. 每个 key 首次出现时，把未打补丁的原始权重（`orig`）fp16 快照常驻 `load_device`（整模型约 1–2 GB，一次性）。
2. 每个 hook 组只缓存**原始 patch 参数**（LoRA A/B 矩阵引用，MB 级，不缓存 merged）。
3. 切组时逐层：`w.copy_(orig)` → 在 `orig` 上以 fp32 重算 `calculate_weight` → `stochastic_rounding`（同 stock 的 per-key seed）→ `w.copy_(out)`，全部在 GPU 内完成（~80 ms/次切换）。

不覆盖的情况一律回退到 stock 实现：CLIP patcher、非 CUDA 权重、`set_func` / `convert_func` 层、任意异常。

## 安装与启用

1. 把本目录复制到 ComfyUI 的 `custom_nodes/hook_delta_cache/`（或直接以本目录作为 custom node 包使用）。
2. **启动后端时设置环境变量** `HOOK_DELTA_CACHE=1`：

   Windows cmd（推荐用 `.cmd` 批处理中转，避免在 WMI/命令行里嵌套引号）：
   ```bat
   set HOOK_DELTA_CACHE=1
   "<ComfyUI>\.venv\Scripts\python.exe" -s "<ComfyUI>\main.py" --extra-model-paths-config "<config>.yaml"
   ```
   PowerShell：
   ```powershell
   $env:HOOK_DELTA_CACHE = "1"
   & "<ComfyUI>\.venv\Scripts\python.exe" -s "<ComfyUI>\main.py"
   ```
   Linux / macOS：
   ```bash
   HOOK_DELTA_CACHE=1 python main.py
   ```
3. 不设该环境变量 = 纯 stock 行为（模块加载但不 patch 任何东西）。
4. 启动日志出现 `[hook_delta] ENABLED - delta cache replaces full-weight hook cache` 即生效；若出现 `[hook_delta] DISABLED - incompatible ComfyUI core: ...` 说明当前 ComfyUI 不兼容，未做任何修改。

## 可选环境变量

| 变量 | 作用 |
|---|---|
| `HOOK_DELTA_TRACE=1` | 打印组构建 / 切换 / 回退的详细日志（调试用，有输出开销） |
| `HOOK_DELTA_FAULT_LOG=<路径>` | 可选：把 `faulthandler` 输出追加到指定文件（崩溃排查用；默认关闭） |

## 已知限制 / 注意事项

- **强依赖 ComfyUI 内部实现**：patch 了 `ModelPatcher.patch_hooks / unpatch_hooks / clear_cached_hook_weights`，并调用 `get_combined_hook_patches`、`get_key_weight`、`use_ejected`、`stochastic_rounding`、`string_to_seed` 等内部函数。升级 ComfyUI 后若这些签名/行为变化，可能回退失效或表现异常——升级后请先用小批 A/B 验证。
- **未覆盖 hook keyframe 中途改 strength**：`_handle_changed_hook_keyframes` 会直接操作 `cached_hook_patches`，本补丁不接管该路径（标准 `CreateHookLora` 工作流不会触发）。
- **仅 CUDA 权重受益**：非 CUDA 设备直接走 stock；CLIP patcher 也走 stock。
- **组数上限 8**：同一 model patcher 缓存到第 8 个 hook 组后再来新组会清空并重建（正常 2–3 组工作流不会碰到）。
- **没有 UI 节点**：`NODE_CLASS_MAPPINGS` 为空，只在后端进程加载时生效；无法在 ComfyUI 界面里切换。
- **显存权衡**：常驻一份 orig fp16（模型大小 ~1–2 GB）换取每次切换省下 PCIe 往返；小模型/小分辨率且不切换多条 hook 时收益有限。不要与「强制全驻留」同时调——历史上强制全驻留会 OOM 到共享内存反而更慢（8.3 s/步）。
- **非 node 市场即装即用包**：未附带 `pyproject.toml` / 版本元数据 / 自动化测试，按需自行补充。

## 来源与改动

- 来源：2026-11-29 定稿的本地实验版本（详细验证记录保存在作者本地工作区，不随包发布）。
- 相对原版的小改动：
  1. 去掉写死的本机 faulthandler 日志绝对路径，改为可选 `HOOK_DELTA_FAULT_LOG` 环境变量；
  2. 入口增加 core 兼容性守卫（缺 `get_key_weight` 或 `ModelPatcher` 三个方法时打印 `[hook_delta] DISABLED - incompatible ComfyUI core` 并整体停用，而不是导入即崩）；
  3. 清理未使用的导入（`time`、`comfy.hooks`），docstring 补充状态/环境变量说明。
  - 核心 delta 逻辑（`_state/_restore_all/_build_group/_apply_group/_patch_hooks_delta` 等）与原版逐行一致，未改动。

## 许可

MIT，见 [LICENSE](LICENSE)。
