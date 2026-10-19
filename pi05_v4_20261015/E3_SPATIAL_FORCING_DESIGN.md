# E3 Spatial Forcing 设计（E3a：只做调研与设计，不含代码改动）

日期：2026-10-15（UTC）。状态：**设计稿，尚未实现、未下载、未占用 GPU**。
适用对象：Task3-2 pi0.5（openpi JAX，`comparison_pi05_v3.py` 的 G 配方），E3 = E1 + 唯一改动「Spatial Forcing 辅助对齐损失」。

---

## 0. 结论速览

1. **SF 是什么**：一种只在训练时使用的辅助损失。取 VLA 中间第 k 层的**视觉 token 隐状态**，经 LayerNorm 和两层 MLP 投影后，与冻结 3D 基础模型 **VGGT** 在同一像素位置的特征做**余弦对齐**。VGGT 特征取最后一层，即 frame/global 两路拼接后的 2048 维特征，并加正弦位置编码。总损失 `L = L_action + α·L_align`。**推理完全不变**：VGGT 和投影头都会丢弃，checkpoint 结构与 E1 相同。
2. **官方代码已有 openpi 版本，但用的是 PyTorch 和 pi0**（`openpi-SF/`）：对齐 PaliGemma 第 12/18 层输出，VGGT 取 `-1` 层，37×37 双线性采样到 16×16，加 PE，用 LayerNorm，α=0.5，余弦损失。论文和代码都没有 pi0.5 结果。不过 pi0.5 的 prefix 路径与 pi0 完全相同（adaRMS 只作用于 action expert），可以直接套用。
3. **落地方案**（全部写在新文件里，不改 vendor 和现有文件）：
   - 取第 12 层隐状态：用两个 depth 分别为 12 和 6 的 `gemma.Module` 实例，加载切片后的堆叠参数，**分两段 scan**。计算量为零增加，并在启动时断言与原 `compute_loss` 数值一致。
   - 投影头放在**独立 pytree 和独立 optax 状态**里，不进入 openpi `TrainState`，因此不改变权重加载、不改变 checkpoint，模型更新路径与 E1 逐字相同。
   - VGGT 目标**离线预计算**：22,973 个训练窗口加 112 个验证窗口，fp16，约 **67.6 GiB**，在 GPU6 上约 **1–1.5 小时**。
   - E1 对 base 相机做随机裁剪和旋转。我们用 **E1 的同一 augmax 随机数**还原几何变换，把同样的变换施加到目标网格上，从而**保留 E1 的增广不变**（SF 原实现是直接关掉几何增广，那会构成第二处改动）。
4. **推荐超参**：α=**0.1**（论文 Table 3 测试过的值，没有用默认的 0.5，理由见 §5）；投影头先在 VLA 冻结的情况下**预拟合 1000 步**；联合阶段投影头 lr 峰值 **2.5e-5**（SF openpi 的默认 lr），VLA 的 lr 与 E1 相同。
5. **需要用户确认的事项**：
   - VGGT-1B 权重许可是 **CC BY-NC 4.0**，代码许可是 Meta 的 **VGGT License**。若比赛涉及商业条款，需要改用经人工审批的 `facebook/VGGT-1B-Commercial`。
   - 需要下载约 5.03 GB 权重和小体积代码。

---

## 1. 论文与官方代码核对（事实表）

来源：
- 论文 arXiv:2510.12276 v2（2025-10-17，ICLR 2026）。
- 官方代码 `OpenHelix-Team/Spatial-Forcing`，MIT 许可，HEAD `372819b31ba9a2c8fc5989edc7d525cb187cecd5`（2026-07-07）。
- 下表中「openpi-SF」指 `openpi-SF/`（PyTorch pi0），「openvla-SF」指 `openvla-SF/`（OpenVLA-OFT）。

| 项目 | 论文 | 官方代码（以代码为准） |
|---|---|---|
| 3D 教师模型 | VGGT，冻结，只取 “VGGT transformer backbone 的 latent representation” | `VGGT(enable_camera=False, enable_point=False, enable_depth=False, enable_track=False, feature_only=True)`（`scripts/train_align_pytorch.py:412-418`）。权重为 README 指向的 `facebook/VGGT-1B/model.pt`（HF revision `860abec…`，**CC BY-NC 4.0**，5,026,874,952 B；同仓库的 `model.safetensors` 为 5,026,367,224 B，sha256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e`）。另有商用版 `facebook/VGGT-1B-Commercial`（gated，需人工审批，`license: other`）。VGGT 代码仓库 `facebookresearch/vggt` 使用 “VGGT License v1 (2025-07-29)”。 |
| 教师输入 | “a set of multi-view images” | openpi 的 224×224 图像，取颜色增广之前的版本；**开启 SF 时所有相机的几何增广都被关掉**（`preprocessing_pytorch.py:59` 中 `if "wrist" not in key and not get_wo_aug`，`:121-125` 保存 `img_wo_aug`）。之后 bicubic 放大到 518×518（`vggt/utils/load_fn.py:236` `preprocess_images_from_openpi`），输入范围为 [0,1]，VGGT 内部再做 ImageNet 归一化（`aggregator.py:201`）。 |
| 多视角 | 多视角联合处理，保证多视角一致性 | 同一时刻的全部相机组成一个 VGGT 序列 `[B,S,3,518,518]`，按 openpi `IMAGE_KEYS` 顺序排列，**base 相机在第一位，作为 VGGT 参考帧**（参考帧有专属的 camera/register token）。 |
| 特征层 | 未写明 | `vggt_layers_align=-1`，即 aggregator 24 层输出中的最后一层。每层输出是 frame 与 global 中间态拼接而成的 **2048 维**特征（`aggregator.py:235-258`）。去掉前 `patch_start_idx=5` 个特殊 token（1 个 camera token 加 4 个 register token）后，剩下 37×37 个 patch。 |
| 位置编码 E | “extra positional embedding” | `_apply_pos_embed`：正弦 UV 网格（`create_uv_grid`，aspect=W/H；`position_grid_to_embed`，omega_0=100）乘以 **ratio 0.1**，在 37×37 网格上与特征相加（`vggt/heads/utils.py:142-153`）。论文消融：不加 PE 为 94.7，加 PE 为 96.9。 |
| 分辨率对齐 | 未写明 | `interpolate_pooling`：bilinear，`align_corners=True`，缩放因子 `1/sqrt(N·S/ref)`，结果为每台相机 37×37→16×16（`heads/utils.py:155-170`）。实际是插值采样，不是平均池化。 |
| VLA 对齐层 | OpenVLA-OFT（32 层）取第 24 层。消融：L1 94.6 / L8 95.7 / L16 93.8 / **L24 96.9** / L32 94.8，无对齐基线 92.7。结论是“较深但不是最深” | openpi-SF 的 pi0 配置为 **`vla_layers_align=12`**，注释写 “total 18 for paligemma-2b”（`training/config.py:480, 798`）。`all_hidden_states[i]` 是**第 i 层的输入**（`gemma_pytorch.py:245`），因此第 12 项等于前 12 个 block 之后的残差流，深度比例为 12/18 = 0.67。openvla-SF 为 24/32。 |
| 对齐哪些 token | 只对齐视觉 token | `prefix_hidden[:, :img_len]`，即全部相机的全部图像 token，不含语言 token 和 action token（`pi0_align_pytorch.py:401-402`）。缺失相机和 padding 像素由 mask 排除（`:420-434`）。 |
| 投影头 | “batch normalization Γ + 两层 MLP” | **代码用的是 LayerNorm，不是 BN**（`use_vlm_norm=True`）：`LayerNorm(llm_dim) → Linear(llm_dim→2·1024) → GELU → Linear(2048→2048)`，xavier_uniform 初始化，偏置为 0（`openpi-SF/src/openpi/models_pytorch/projectors.py`）。 |
| 损失 | `L_align = −(1/N) Σ_i S[MLP·Γ(x_i), f_i^3D + E]`，S 为余弦相似度 | 每个 token 先做 L2 归一化，再计算 `1 − mean_{有效 token} cos`，最后在 batch 内取平均（`projectors.py: compute_align_loss_cosine`）。目标侧除余弦本身的 L2 归一化外，没有其他归一化。 |
| 损失权重 α | 附录 A Table 3：α=0 → 73.2，0.02 → 92.2，0.1 → 92.8，**0.5 → 93.6**，2.5 → 86.6，12.5 → 81.2。原话称过大的权重 “may destabilize the VLA visual modality and interfere with the original robot action prediction” | 两份官方配置都是 `align_loss_coeff=0.5`（`train_align_pytorch.py:559`：`loss = action + coeff·align`）。 |
| 优化 | 未详述 | openpi-SF：模型和投影头共用**同一个 AdamW、同一 lr**（未覆盖配置，即 openpi 默认 `CosineDecaySchedule`：warmup 1000、峰值 2.5e-5、decay 30k、末值 2.5e-6）。**梯度裁剪只作用于模型参数**（`:485-490, :569`）。示例配置为 pi0 全参微调，batch 16，20k 步，无 EMA。openvla-SF：LoRA r32，lr 5e-4，batch 8×8 GPU，150k 步，`--image_aug True`。 |
| 基座 VLA | OpenVLA-OFT（LIBERO）；π0 + LoRA（RoboTwin 2.0，30k 迭代，1×H100）；真机 AgileX | openpi-SF 的 `PI0Pytorch` 支持 `pi05` 开关，但官方没有发布 π0.5 实验。 |
| 报告收益 | LIBERO 平均 98.5，对比 OpenVLA-OFT 97.1（Table 1）；消融 92.7→96.9（150k 步）；“训练加速最高 3.8×”“数据效率 5.9×”；RoboTwin 全部任务优于 π0（只有图）；真机若干任务提升（只有图，文中称叠玻璃杯任务约 +47.5%） | — |
| 训练期专用 | 推理时 “no additional structures or computational overhead” | 推理路径不变，VGGT 与投影头仅训练时使用。 |

**论文与代码不一致之处**：BN 与 LN（代码用 LN）；论文没写 VGGT 层号（代码用最后一层）；论文写 “normalized spatial representations”，代码只有余弦内的 L2 归一化。**本设计一律以代码为准**。

---

## 2. 在我们 openpi JAX pi0.5 中的对应位置

以下均为服务器上 `comparison/vendor/openpi/` 中的文件（只读引用，**不修改**）。

| 事实 | 位置 |
|---|---|
| `gemma_2b`：width 2048，depth **18**，mlp 16384 | `src/openpi/models/gemma.py:79-86` |
| SigLIP So400m/14，`pool_type="none"`，`num_classes=2048`（经 `head` Dense 投影到 2048 维），每个相机 224/14 = 16×16 = **256** 个 token | `src/openpi/models/pi0.py:81-90`，`siglip.py:284-288` |
| prefix 顺序为相机 token 在前、文本 token 在后。图像按 `obs.images` 的顺序 = `IMAGE_KEYS`（`base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`），即 **token [0:256] = left_back_camera，[256:512] = left_wrist_camera，[512:768] = back_wrist_camera**（相机映射见 `comparison/data_protocol.json` 的 `cameras`）。prefix 共 768 + 128 = 896 个 token | `pi0.py:113-133`，`model.py:39-47` |
| prefix-LM 掩码：prefix 不能看 suffix（action token），所以 **prefix 的中间隐状态与 suffix 无关** | `pi0.py:19-44, 203-208` |
| 训练前向：一次联合调用 `PaliGemma.llm([prefix, suffix], …)`，只返回 final-norm 之后的输出和 kv_cache，**中间层残差流不暴露** | `pi0.py:209-211` |
| 18 层由 `nn.remat(Block)` 加 `nn.scan` 实现，参数沿第 0 轴堆叠（`variable_axes={"params":0}`） | `gemma.py:359-380` |
| `__call__`：cast 到 `embed_dtype`（bf16）→ mask 扩维 → `self.layers(...)` → `final_norms` | `gemma.py:389-411`（`:400`, `:401`, `:405`, `:409-411`） |
| 训练增广：非 wrist 相机执行 `RandomCrop(212,212) → Resize(224,224) → Rotate(±5°) → ColorJitter`；wrist 相机只有 ColorJitter。每台相机都用 `jax.random.split(rng, B)` 生成逐样本子 key，再 vmap | `model.py:144-205`（`:168-187`） |
| `compute_loss` 中 `rng` 拆成 preprocess/noise/time 三份 | `pi0.py:192-197` |
| openpi `train_step`：`fold_in(rng, step)`、`nnx.value_and_grad(argnums=DiffState)`、`state.tx.update` | `scripts/train.py:137-191`（`:153`, `:157-162`） |
| AdamW：b1 0.9，b2 0.95，eps 1e-8，wd 1e-10，`clip_by_global_norm(1.0)` | `src/openpi/training/optimizer.py:66-85` |
| 权重加载只允许按 regex（默认 `.*lora.*`）缺键，所以把新参数放进模型 params 会导致加载失败 | `src/openpi/training/weight_loaders.py:76-` |
| `ToNNX.__call__` 内部调用 `module.apply(variables, …, method=method)`，变量由 `bv.nnx_attrs_to_linen_vars` 还原 | `.venv/…/flax/nnx/bridge/wrappers.py:131-164`，`variables.py:192-207`（flax 0.10.2，jax 0.5.3） |
| augmax 0.4.1：`Chain` 拆成 `GeometricChain` 和 `ColorspaceChain` 两个子链，rng 按子链数 N=2 split；DENSE 输入走与图像相同的双线性重采样（constant 填 0）；颜色变换只作用于 IMAGE 类型 | `augmax/optimized.py:19-62`，`base.py:86-88`，`geometric.py:94-131`，`colorspace.py:33-42` |

我们的训练器（`/nvme4/tower-challenge-training/comparison_pi05_v3.py`）：`make_batch` 在 `:102-123`；`train_step` 的 jit 在 `:205-206`；采样循环在 `:248-258`（`np_rng.integers(len(train_ids), size=8)`）；验证在 `:218-235`，用 `Data.eval_ids('validation')` 取 7 个 episode × 16 个固定窗口；`save_params` 在 `:237-243`，只保存推理参数。

数据：`prepared/<ep>/images.npy` 为 uint8 `[T,3,224,224,3]`，**没有 letterbox padding**（抽查无全黑行或列）。训练集 40 个 episode、23,573 帧，`train_windows` = 22,973（`i ∈ [0, T−15)`）；验证评测窗口 112 个。

---

## 3. 设计

### 3.1 取第 12 层视觉隐状态（推荐方案 A：分段 scan，零额外计算）

做法是不改 `gemma.py`，在新训练器中复刻 `gemma.Module.__call__`，但把 18 层 scan 拆成 `[0:12]` 和 `[12:18]` 两段：

```python
from flax.nnx.bridge import variables as bv
from openpi.models import gemma as G

def llm_params(model):  # 与 ToNNX.__call__ 相同的还原方式
    llm = model.PaliGemma.llm
    return bv.nnx_attrs_to_linen_vars({n: getattr(llm, n) for n in llm.linen_attributes})['params']

CFG = [G.get_config('gemma_2b'), G.get_config('gemma_300m')]
def mod(depth):  # 与 pi0.py:73-80 同构，只是 depth 不同
    return G.Module(configs=[dataclasses.replace(c, depth=depth) for c in CFG], embed_dtype='bfloat16', adarms=True)
run_layers = lambda m, xs, pos, mask, cond: m.layers(xs, None, pos, mask, cond, True)   # = gemma.py:405
run_norms  = lambda m, xs, cond: [f(e, a)[0] if e is not None else e
                                  for f, e, a in zip(m.final_norms, xs, cond, strict=True)]  # = gemma.py:409-411

def tapped_llm(model, xs, positions, attn_mask, adarms_cond, k=12):
    p = llm_params(model)
    pa = {**p, 'layers': jax.tree.map(lambda x: x[:k], p['layers'])}
    pb = {**p, 'layers': jax.tree.map(lambda x: x[k:], p['layers'])}
    xs = jax.tree.map(lambda e: e.astype(jnp.bfloat16), xs)          # = gemma.py:400
    mask = jnp.asarray(attn_mask)[:, None, :, :]                       # = gemma.py:401
    h, _ = mod(k).apply({'params': pa}, xs, positions, mask, adarms_cond, method=run_layers)
    tap = h[0]                                                         # 前 12 个 block 之后的 prefix 残差流
    h, _ = mod(18 - k).apply({'params': pb}, h, positions, mask, adarms_cond, method=run_layers)
    return mod(18 - k).apply({'params': pb}, h, adarms_cond, method=run_norms), tap
```

- 第 12 层的含义与 openpi-SF 的 `all_hidden_states[12]` 一致：前 12 个 block 之后、final norm 之前的残差流（bf16）。
- 在 `nnx.value_and_grad` 内部，`llm_params` 读到的是 tracer，切片可微，梯度会回到原堆叠参数，没有额外的参数副本。每层都有 remat，分段不会改变显存。
- **启动断言**：同一 batch、同一 rng 下，本函数得到的 per-sample `chunked_loss` 必须与 `model.compute_loss(rng, obs, actions, train=True)` 一致（相对误差 ≤1e-3，bf16 融合差异；实际差异写入日志）。
- **备选方案 B**（仅在 A 的断言失败时启用）：另跑一次只含 prefix 的前 12 层前向（`mod(12)` 加 `[prefix, None]`）取隐状态，主前向照旧。数学上等价（prefix 不依赖 suffix），代价是每步多算 12/18 的 PaliGemma prefix 前向和反向，预计 step 时间增加约 50–60%。
- 不采用的方案：`nn.intercept_methods` 或 `sow`（scan 的 `variable_axes` 中没有 intermediates 集合）；改 vendor 文件（违反规则）；用 kv_cache 中第 12 层的 K/V 代替隐状态（偏离 SF 定义）。

### 3.2 投影头与训练状态（方案 A：独立 pytree 和独立优化器）

```python
class SFProjector(nnx.Module):   # 对齐 openpi-SF projectors.AlignProjector(use_vlm_norm=True)
    def __init__(self, rngs):
        xi, z = nnx.initializers.xavier_uniform(), nnx.initializers.zeros
        self.norm = nnx.LayerNorm(2048, epsilon=1e-5, rngs=rngs)            # torch LayerNorm 默认 eps
        self.fc1 = nnx.Linear(2048, 2048, kernel_init=xi, bias_init=z, rngs=rngs)  # llm_dim → 2·vggt_dim
        self.fc2 = nnx.Linear(2048, 2048, kernel_init=xi, bias_init=z, rngs=rngs)
    def __call__(self, h):
        h = self.norm(h.astype(jnp.float32))
        return self.fc2(jax.nn.gelu(self.fc1(h), approximate=False))       # torch nn.GELU 默认 erf
```

- 参数量 8,396,800，fp32 加 Adam 两个矩，合计约 0.1 GB。
- **不放进 openpi `TrainState`**，原因有三：一是 G42 checkpoint 缺少这些键，`_merge_params` 会拒绝加载；二是放进去后 checkpoint 和部署参数树都会变；三是 `clip_by_global_norm(1.0)` 会把投影头梯度算进全局范数，改变 VLA 的裁剪行为。
- 实现方式：训练器另外持有 `(proj_graphdef, proj_params, proj_opt_state)`，用 `optax.adamw(sched_proj, b1=.9, b2=.95, eps=1e-8, weight_decay=1e-10)`，**不裁剪**（openpi-SF 也只裁剪模型参数）。
- VLA 的更新沿用 `state.tx.update(grads_model, state.opt_state, params)`，与 `train.py:160-166` 逐字相同。
- 保存：`best_and_final` 中的模型参数与 E1 格式**完全相同**，现有 policy server 可直接部署。投影头另存为 `runs/<name>/sf_projector/<step>.npz`（约 34 MB），只用于分析。

### 3.3 目标与 E1 几何增广对齐（base 相机 warp）

- wrist 两路只有颜色增广，没有几何变换，直接使用预计算的 16×16 目标，与 SF 完全一致。
- base 相机在 E1 中经过 crop、resize、rotate，最大位移约 20 px（约 1.4 个 token），典型位移约 0.5–1 个 token。处理步骤如下：
  1. 在 step 内用与 `preprocess_observation` **完全相同的 rng 路径**：`preprocess_rng`（来自 `pi0.py:192` 的 split）→ `split(preprocess_rng, B)` → 每个样本的 key。调用**同一条** `augmax.Chain(RandomCrop(212,212), Resize(224,224), Rotate((-5,5)), ColorJitter(.3,.4,.5), input_types=[IMAGE, DENSE])`，输入为 `[image01, coord]`，其中 `coord` 是 224×224×3 的 (y, x, 1) 坐标图。
  2. 由于 rng 只按子链数 split（`base.py:88`），坐标采样只依赖形状（`geometric.py:94-127`），颜色变换不作用于 DENSE（`colorspace.py:38-41`），所以**输出图像必须与 E1 的增广图像逐像素相同（启动断言）**，`coord` 就是每个输出像素对应的源坐标。
  3. 取每个 token 中心（14j+6.5）处的源坐标。仿射变换下，对周围 2×2 像素做双线性平均即为精确值。第三通道小于 0.999（落入旋转产生的黑角）或源坐标越界的 token 记为**无效**，不计入损失，与 SF 的 padding mask 同义。
  4. 映射 `u = (src − 6.5)/14` 即 SF 隐含的「第 j 个目标格对应第 j 个 token」。用它在存储的 16×16 目标上做双线性采样，clamp 到 [0,15]。恒等变换时与 SF 完全相同。
- 位置编码：存储时不含 PE。由于双线性插值是线性的，`pool(F+PE) = pool(F) + pool(PE)`，所以训练时在**输出 token 位置**加上预计算的 `pe16`。这样对 wrist 相机和未增广的情况与 SF 逐值相同。对 warp 后的 base 相机，PE 标注的是 token 自身位置（VLA token 只知道自己的位置，不知道裁剪偏移）。PE 幅值 ratio 为 0.1，影响很小。
- 验证集诊断不做增广（`train=False`），不需要 warp。

### 3.4 损失

```python
def align_loss(pred, tgt, valid):                       # [B,768,2048], [B,768,2048], [B,768]
    pn = pred / jnp.maximum(jnp.linalg.norm(pred, axis=-1, keepdims=True), 1e-12)   # = torch F.normalize
    tn = tgt.astype(jnp.float32); tn = tn / jnp.maximum(jnp.linalg.norm(tn, axis=-1, keepdims=True), 1e-12)
    cos = jnp.sum(pn * tn, -1)
    return jnp.mean(1 - jnp.sum(cos * valid, -1) / jnp.sum(valid, -1))
total = action_loss + alpha * align_loss
```

其中 `pred = proj(tap[:, :768])` 覆盖全部 3 台相机的 768 个图像 token，不含 128 个文本/状态 token。投影头与损失用 fp32 计算（代价可忽略，SF 用 bf16 autocast，属于实现细节）。

### 3.5 训练步与 E1 的同一性

自定义 `sf_train_step` 逐行复刻 `train.py:137-191` 和 `pi0.py:188-214`，只增加 align 项：
- `train_rng = fold_in(rng, state.step)`；`rng, init_rng = split(key(42))` 与 E1 相同。
- `preprocess/noise/time` 的 split、增广、噪声、时间采样都与 E1 相同。
- `np_rng = default_rng(42)`，每步 `integers(len(train_ids), size=8)`。预拟合阶段使用另一组 RNG，**不消耗** `np_rng`。
- 因此 **E3 的 action 路径与 E1 看到完全相同的 batch、增广、噪声和 t**，唯一差别是 α·L_align 的梯度（以及 XLA 浮点不确定性）。
- `info['loss']` 记录 action loss，与 E1 的 `train_loss` 可比。另记 `align_loss`、`align_cos`、投影头梯度范数、`grad_norm_total`（模型梯度，已含 align 部分；为避免与 E1/E2/G42 只含 action 的 `grad_norm` 混淆，E3 不写 `grad_norm` 这一列，只看 action 的梯度用每次评估的 `grad_action_norm`）和裁剪步数 `clipped_steps`。

### 3.6 投影头预拟合（stage 0，VLA 冻结）

- 预拟合 1000 步，batch 8，使用独立 RNG（`np` 种子 4242，jax `key(4242)`）。增广与训练相同（target 同样 warp）。
- 只跑 SigLIP 和 prefix 的前 12 层前向，并对 tap 做 `stop_gradient`，预计每步约 0.15 s，合计约 3–5 分钟。
- 投影头用 AdamW：峰值 lr 1e-4，warmup 50，余弦衰减到 1e-5。
- 结束后保留投影头参数，**重新初始化**它的 Adam 状态，进入 stage 1。
- 这一阶段不改动 VLA 的任何参数，也不消耗 E1 的数据和随机数流。

---

## 4. VGGT 目标预计算（E3b，GPU6，E1 结束后执行）

- **新文件**：`/nvme4/tower-challenge-training/evaluation/pi05_v4_20261015/sf_vggt_targets.py`。用 `comparison/vendor/openpi/.venv/bin/python` 运行，该环境已有 torch 2.7.1+cu126、einops、safetensors 和 huggingface_hub，**不安装任何包、不改 venv**。
- **前置检查**：`systemctl is-active tower-e1-g42cont` 不为 active，且 `nvidia-smi` 显示 GPU6 的 memory.used < 2 GiB；然后设置 `CUDA_VISIBLE_DEVICES=6`。
- **代码**：`facebookresearch/vggt` 固定在 commit `a288dd0f14786c93483e45524328726ab7b1b4ce`，下载到 `evaluation/pi05_v4_20261015/third_party/vggt_a288dd0/`，通过 `sys.path` 引入，只 import `vggt.models.aggregator.Aggregator`。
- **权重**：`facebook/VGGT-1B@860abec7937da0a4c03c41d3c269c366e82abdf9/model.safetensors`（5,026,367,224 B）。选 safetensors 而不是 `model.pt`，是为了避免 pickle 反序列化。使用前校验 sha256 `f164acf6…0467e`，再以 `strict=True` 加载 `aggregator.*` 键。
- **下载方式**：只在命令行设置 `HTTPS_PROXY/HTTP_PROXY=http://127.0.0.1:7890`、`HF_HUB_DISABLE_XET=1`、`HF_HOME=/nvme4/tower-challenge-training/comparison_mt/tmp/hf_home`。`TMPDIR`、`TORCH_HOME`、`XDG_CACHE_HOME` 指向 `evaluation/pi05_v4_20261015/tmp`，不写根分区。
- **流程**（每批 16 个时刻）：
  1. uint8 → /255 → `[16, S=3, 3, 224, 224]`，相机顺序为 left_back、left_wrist、back_wrist（= `IMAGE_KEYS`，base 作为参考帧）。
  2. `F.interpolate(…, (518,518), 'bicubic', align_corners=False)`，不 clamp，与 SF 相同。
  3. `torch.autocast(bf16)` 下运行 aggregator，取 `out[-1][:, :, 5:, :]` → `[16,3,1369,2048]`。
  4. 转 fp32 并 reshape 为 `[48,2048,37,37]`，再 `F.interpolate(size=(16,16), 'bilinear', align_corners=True)`。这与 SF 的 scale_factor 写法在输出为 16 时等价，且避免了 floor 可能取到 15 的问题。
  5. 存为 fp16 `[16,3,16,16,2048]`（断言有限，且 max|x| < 6e4；若越界改存 bf16 位模式），写入每个 episode 的 `open_memmap`。
- **PE 表**：用 SF 的原函数（`create_uv_grid(37,37,aspect=1)` 和 `position_grid_to_embed(·, 2048, omega_0=100)`）计算后 ×0.1，在 37×37 上生成，再 bilinear（align_corners）插值到 16×16，存为 `pe16.npy`（fp32 `[16,16,2048]`）。
- **覆盖范围**：
  - 训练窗口 22,973 个（`i ∈ [0, T−15)`，与 `train_ids` 一一对应；E1 的 `pad_end=0`）。
  - 验证窗口 112 个（`Data.eval_ids('validation')`）。
  - **不处理测试集**。
- **输出位置**：`evaluation/pi05_v4_20261015/vggt_targets/{<episode>.npy, val_eval.npy, pe16.npy, manifest.json}`。manifest 记录权重 sha、代码 commit、protocol sha、各文件 shape 与 sha256、max|x|、耗时、GPU 型号，并抽 4 帧重算以验证确定性。
- **磁盘**：22,973 × 3 MiB = **67.3 GiB**，验证 0.33 GiB，权重 4.7 GiB。/nvme4 剩余 1.6 TB，远高于 20 GiB 下限；根分区不写入。
- **时间估算**：每个时刻约 10.3 TFLOP（3×1374 token；DINOv2-L、24 层 frame、24 层 global 各约 0.3B 参数，合计约 7.5 TFLOP 线性运算；注意力约 2.8 TFLOP）。总计 23,085 个时刻 ≈ 2.4×10^17 FLOP。H20 bf16 峰值 148 TFLOPS，按 40–60% 利用率约 **45–70 分钟**，计划留 1.5 小时。先计时 64 个时刻再外推；若超过 2 小时就暂停并汇报。

---

## 5. 超参数（建议值与理由）

| 超参 | E3 取值 | 来源 / 理由 |
|---|---|---|
| 与 E1 共用的部分 | init = G42 s42 15000 params；7500 步；峰值 lr 5e-6；warmup 100；余弦衰减到 5e-7；seed 42；batch 8；`--phase-input events`；`best_and_final`；每 500 步评估同样的 112 个窗口；AdamW 与 clip 1.0；同样的增广 | 受控比较的要求 |
| 对齐层 k | **12**（前 12/18 个 block 之后） | openpi-SF 的 pi0 官方值；gemma_2b 同为 18 层 |
| VGGT 层 | 最后一层（-1），frame 加 global 共 2048 维 | 官方值 |
| 目标处理 | 37×37 加 PE（ratio 0.1，omega 100）→ bilinear（align_corners）到 16×16 | 官方值 |
| 投影头 | LN(2048, eps 1e-5) → Linear 2048→2048 → GELU(erf) → Linear 2048→2048，xavier，偏置 0 | 官方代码（论文写 BN，以代码为准） |
| 损失 | 1 − 有效 token 上的平均余弦，再取 batch 平均 | 官方值 |
| 对齐 token | 3 台相机共 768 个图像 token；base 相机 warp 后失效的 token 被 mask | 官方值；mask 规则同 SF 的 padding mask |
| **α** | **0.1**（偏离默认 0.5） | 论文 Table 3 显示 0.02、0.1、0.5 处于平台（92.2、92.8、93.6），2.5 和 12.5 明显下降（86.6、81.2），作者原话提醒过大权重会扰乱视觉表征、干扰动作预测。SF 的联合训练通常从基座开始，那时动作梯度较大：G42 自身前 500 步 grad-norm 中位数为 0.2–1.5。我们是**已收敛模型的低 lr 续训**：E1 的动作梯度中位数为 0.06–0.09，G42 在 12k–15k 步为 0.03，即 action loss 约 0.0004–0.001，梯度小 3–25 倍。同一个 α 下 align 项的相对占比会被放大数倍，0.5 可能落进论文中有害的 ≥2.5 区间。0.1 是论文测过、且到有害区还有 25 倍余量的值。若 E3 无害而 GPU6 有空，可另跑 α=0.5 作为“论文默认”对照（E3-α0.5，需另行批准）。 |
| 投影头 lr（联合阶段） | 峰值 **2.5e-5**，warmup 100，余弦衰减到 2.5e-6（7500 步） | SF openpi 中投影头与模型同 lr，即默认的 2.5e-5。E1 固定 VLA 的 lr 为 5e-6，若投影头也用 5e-6，其累计学习量（Σlr ≈ 0.02）只有 SF（约 0.3）的 1/15，几乎训不动，这时 VLA 会被迫去对齐一个近乎随机的头。 |
| 投影头预拟合 | **1000 步**，VLA 冻结，lr 1e-4（warmup 50，余弦到 1e-5），独立 RNG | SF 从随机头开始联合训练，这一暂态只占其 20k–150k 步中的一小段；在我们 7500 步的低 lr 续训里，它会占去相当比例并作用于已收敛的 VLA。预拟合不改变 VLA，也不消耗 E1 的数据和随机数流。 |
| 投影头优化器 | AdamW(b1 .9, b2 .95, eps 1e-8, wd 1e-10)，**不裁剪** | 与 openpi AdamW 一致；SF 只裁剪模型参数 |
| VGGT 输入 | 预处理后的 224 图像 bicubic 放大到 518；颜色增广前；3 视角联合；base 为参考帧 | 与 SF 相同（SF 也是 openpi 的 224 图像） |
| 几何增广 | **保留 E1 的增广**，对目标做同样的 warp | SF 关掉了几何增广；我们若照做，就会成为相对 E1 的第二处改动 |

**不推荐「严格照搬论文」的变体**（α=0.5、无预拟合、投影头 lr=5e-6、关闭几何增广）：它相对 E1 有 3 处改动，且后两项在续训场景下削弱了对照的意义。

---

## 6. 显存与速度影响

- **显存**：E1 和 G42 的峰值为 53.2 GiB，上限 85.6 GiB（`XLA_PYTHON_CLIENT_MEM_FRACTION=.90`）。新增部分：
  - 投影头加 Adam：0.1 GB
  - 每步目标：8×768×2048 fp16 = 25 MB
  - 投影头激活：约 0.1 GB
  - 分段 scan 不增加 remat 存储

  预计峰值约 54 GiB。若开启 §7 的“分项梯度范数”诊断，会临时多一棵 fp32 梯度树（约 13 GB），仍低于上限。
- **速度**：E1 和 G42 约 1.22–1.27 s/step。新增部分：
  - 投影头前向加反向约 3×10^11 FLOP，约 3 ms
  - warp 与 gather 可忽略
  - host 端每步多读 24 MiB 目标（来自 page cache，内存 1.3 TB 空闲）

  合计 < 3%。7500 步约 2.6–2.7 小时，另加预拟合与编译约 15 分钟。
- **备选方案 B**：+50–60% step 时间，约 4 小时。

---

## 7. 启动自检、日志与停止规则

**启动断言**（任一失败即退出，不自动重试）：
1. 方案 A 分段前向与 `model.compute_loss` 的 per-sample loss 一致（rtol 1e-3）。
2. 带 DENSE 输入的 augmax 副本生成的 base 图像与 `preprocess_observation` 的输出逐像素一致。
3. `list(obs.images) == IMAGE_KEYS`，且 `protocol['cameras']` 等于 `['left_back_camera','left_wrist_camera','back_wrist_camera']`。
4. `vggt_targets/manifest.json` 中的 sha 校验通过，且覆盖所有 22,973 个训练窗口和 112 个验证窗口。
5. E1 的超参逐项相等，并把 E1 的 `config.json` 关键字段写入 E3 的 `config.json` 以作对照。

**日志字段**：
- `progress.jsonl`：E1 原有字段（但 `grad_norm` 改名为 `grad_norm_total`，含义见 3.5），加上 `align_loss`、`align_cos`、`proj_grad_norm`、`clipped_steps`。
- `metrics.jsonl`：**v3 的全部指标**（`normalized_active_mse`、`active_joint_*`、`gripper_mae`、`transition_gripper_mae` 等，同一个 `metrics()`），加上 `val_align_cos`（112 个验证窗口，无增广）。
- 每 500 步在一个固定训练 batch 上记录 `‖∇L_action‖` 和 `‖α∇L_align‖`，范围限于共享参数（SigLIP 加 PaliGemma 第 0–11 层），并记录二者之比，为后续调整 α 提供依据。

**预注册停止规则**：若从 step 1000 起，连续两次评估的验证 `normalized_active_mse` 都超过 E1 同一步数值的 2 倍，就停止训练、保留已有 checkpoint 并汇报。不自动改 α 重跑。

**选模规则**：与 E1 相同，按最低验证 `normalized_active_mse` 选 best，同时保留 final。闭环用 Isaac 复刻环境，按 5 mm 和 10 mm 两个口径，与 G42 和 E1 逐条配对比较（不在本文范围）。

**可选事后探针**（约 10 分钟 GPU）：在 G42、E1-final、E3-final 三套冻结特征上，用同一种子各训练一个新投影头（1000 步），比较验证余弦，以确认 E3 的表征确实更接近 VGGT，而不只是投影头拟合得更好。

---

## 8. 风险与未决问题

1. **场景差异**：论文的收益（收敛更快、数据效率更高）都是从基座训练得到的。我们是 7500 步、低 lr 的续训，效果可能很小；验证 MSE 也未必反映空间精度。真正的判据是闭环 5 mm 和 10 mm 的配对比较。
2. **α 的尺度**：见 §5。α=0.1 是有依据的推断，不是测量值。§7 的梯度比日志用于事后校正。
3. **对齐梯度会改动 SigLIP 和 PaliGemma 第 0–11 层**，而这些层的 K/V 在所有层都被 action expert 读取，可能扰动动作。由停止规则兜底。
4. **许可**：VGGT-1B 权重为 CC BY-NC 4.0，代码为 VGGT License。教师模型只在训练时使用，不随 policy 分发，但最终权重是借助它训练出来的。**需用户确认比赛用途属于非商业研究**；否则需申请 `VGGT-1B-Commercial`（人工审批）。
5. **fp16 存储溢出**：有断言兜底，备选为 bf16 位模式存储。
6. **VGGT 输入是 224 图像放大到 518**（与 SF 相同），质量不如原始分辨率。若要改用 HDF5 原图，需要精确复现 prepared 图像的几何映射，不放在 E3 里做。
7. **数值等价性**：分段 scan 与单段 scan 在 bf16 下可能有融合差异。若超出容差，改用方案 B（更慢）。
8. **磁盘**：需 67.6 GiB；训练前后都检查 20 GiB 下限。

---

## 9. 实施步骤与时间线（UTC，需按任务分配执行）

| 步骤 | 内容 | GPU | 预计 |
|---|---|---|---|
| E3b-0 | 在 E1 运行期间进行（不占 GPU）：下载 VGGT 代码（固定 commit）和 `model.safetensors`（5.03 GB，经代理），校验 sha256；编写 `sf_vggt_targets.py` 和 `comparison_pi05_v5_sf.py`，本地与服务器镜像（LF，sha256 一致） | 无 | 19:50 之前 |
| E3b-1 | E1 结束确认（`is-active` 加 nvidia-smi），预计算 VGGT 目标，写 manifest | GPU6 | 约 20:00–21:15 |
| E3c-0 | 冒烟测试：启动断言，预拟合 1000 步，联合训练 20 步（独立 run 名，跑完删除或保留为 smoke） | GPU6 | 约 20 分钟 |
| E3c-1 | 正式 E3：`comparison_pi05_v5_sf.py --steps 7500 --peak-lr 5e-6 --warmup-steps 100 --phase-input events --checkpoints best_and_final --init-params …/G42/15000/params --sf-alpha 0.1 --sf-layer 12 --sf-proj-lr 2.5e-5 --sf-prefit-steps 1000 --sf-prefit-lr 1e-4 --sf-targets evaluation/pi05_v4_20261015/vggt_targets --deadline-utc <另定>`，经 `run_train3.sh` 或同构脚本启动，GPU 设为 6 | GPU6 | 约 2.8 小时，约 00:30 结束 |
| 之后 | 汇总 E1、E2、E3、G42 的验证指标；在 Isaac 上按 5 mm 和 10 mm 做配对闭环评测 | — | — |

---

## 10. 来源

- 论文 HTML v2：https://arxiv.org/html/2510.12276v2 （摘要页：https://arxiv.org/abs/2510.12276v2 ；ICLR 2026：https://iclr.cc/virtual/2026/poster/10008280 ；项目页 spatial-forcing.github.io）
- 官方代码：https://github.com/OpenHelix-Team/Spatial-Forcing （commit 372819b31ba9a2c8fc5989edc7d525cb187cecd5）
  - `openpi-SF/src/openpi/models_pytorch/pi0_align_pytorch.py`
  - `openpi-SF/src/openpi/models_pytorch/projectors.py`
  - `openpi-SF/scripts/train_align_pytorch.py`
  - `openpi-SF/src/openpi/training/config.py`
  - `openpi-SF/src/vggt/heads/utils.py`
  - `openpi-SF/src/vggt/utils/load_fn.py`
  - `openpi-SF/src/openpi/models_pytorch/preprocessing_pytorch.py`
  - `openpi-SF/src/openpi/models_pytorch/gemma_pytorch.py`
  - `openvla-SF/train.sh`
  - `openvla-SF/prismatic/models/projectors.py`
- VGGT 权重：https://huggingface.co/facebook/VGGT-1B （cc-by-nc-4.0）；https://huggingface.co/facebook/VGGT-1B-Commercial （gated）
- VGGT 代码：https://github.com/facebookresearch/vggt （VGGT License；commit a288dd0f14786c93483e45524328726ab7b1b4ce）
- 本地与服务器证据：`comparison/vendor/openpi`（commit 215abfb217dbac7d5f1273282331b9b1866c0479）；`comparison/runs/pi05v3_G_events_s42_20261014/{config,metrics,progress}`；E1 运行目录 `comparison/runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015/`（截至 17:25 UTC 已到 step 700）。
