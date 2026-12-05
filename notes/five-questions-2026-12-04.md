# kv-block-mass 五问审计（2026-12-04）

> 题面：`.agent-memory/prompts/five-questions.md`（唯一权威）；本次提示词由
> `python3 scripts/five_questions.py prompt --project kv-block-mass` 取得，与题面同文（只替换落盘路径）。
> 审计时仓库 HEAD = `2fa0dfb`，本报告两项修复后的 HEAD = `884ac73`。
> 本文件为**新建**（此前 `notes/` 目录不存在），无他人内容被覆盖。

## 机器护栏状态（必须先声明，影响第①条的取材方式）

```
$ python3 scripts/resource-guard.py --check ; echo exit=$?
[CRIT] CPU空闲 50.19% (load 11.8) | 内存 4.44/14.97G = 29.66% | swap 45.33%
 磁盘 crit: / 已用 95.89% > 95.0% 且只剩 18.9G（磁盘 crit：只告警，不熔断 CPU）
exit=2
```
唯一红维度是**磁盘**（95.89%），CPU/内存/GPU 三维为绿。因此本次**没有跑** GPU 基准、
没有装任何依赖、没有跑超过 2 分钟的任务；所有实测都用 `OMP_NUM_THREADS=1/2 nice -n 15 timeout`
的单核小任务完成（最长一次 6.3 s）。凡需 GPU 的结论一律标「未实测」。仓库原有的 GPU 数字（T4/ROCm）
只能引用不能复核，第①条据此把重点放在**模型预测 vs 实测偏差**上。

---

## 第 1 节 · 性能能不能 100×

### 1.1 先说结论

**不能，而且方向也不对。** 这个包的核心是「一次稠密 N² 注意力的列和」，工作量 ∝ B·H·N²·D；
仓库自己实测的最好成绩是同硬件下 triton 89.76 ms vs reference 161.34 ms = **1.8×**（README），
本机能复核的那条优化（causal early-exit）实测 **1.86×/2.42×**。要做到 100×，只有两条路：
(a) 换掉数学（子采样 → 变成近似算法，误差换速度，见 1.4 实测）；
(b) 换精度（fp16/TF32 tensor core），但那会毁掉仓库赖以立身的「bit-identical」契约。

### 1.2 模型预测 vs 实测：`causal_skip` 的加速比

模型：chunk=C 时，跳过第 k 个 chunk 之后的列，总工作量 = Σ_{k=0}^{K-1} C·(k+1)C = N²(K+1)/(2K)，
故期望加速比 = N/((N+C)/2)（C=256）：

| N | 理论加速比 | 本次实测 | 偏差 |
|---|---|---|---|
| 2048 | 1.78× | **2.42×** | 实测**优于**模型 36% |
| 4096 | 1.88× | **1.86×** | −1%（吻合） |

```
$ cd kv-block-mass && OMP_NUM_THREADS=2 nice -n 15 python3 bench/bench_causal_skip.py
| 2048 | 144.3 | 59.7 | 2.42x | 0.00e+00 |
| 4096 | 447.8 | 240.8 | 1.86x | 0.00e+00 |
```
（列含义见 `bench/bench_causal_skip.py`：N / 基线 ms / 优化 ms / 加速比 / 两次输出 max|diff|。）

**偏差的来源是可解释的**：模型只算 QK 的 FLOP，而基线还要在**完整 N 列**上做
`masked_fill`+`softmax`+`sum`（`src/kvblockmass/reference.py:139-150`），
跳过列把这些也砍掉了，所以 N=2048 时实测高于模型。到 N=4096 两者收敛到模型值，
说明**模型在工作量主导区是对的**，低 N 区被固定开销和归约带宽污染。

⚠️ **README 声称的 2.36×/2.86×（N=4096）在这台机上不可复现**（实测 1.86×）。
README 原文还把「~2.4–2.8× 与 bit-identical 是稳定结论」写成结论——那是在别的机器/负载下测的，
本机复现不了就不该当结论。这是第⑤节第一个打磨项（README 数字要有可复跑出处）。

### 1.3 代价模型（ms ∝ N²·D·B·H）的拟合残差

```
$ OMP_NUM_THREADS=1 python3 - <<'EOF'  # 单线程 reference，B=H=1，D=64，causal，chunk=256
  N=  512 ms=    3.98  ms/N^2(us)=15200.6
  N= 1024 ms=   15.00  ms/N^2(us)=14305.3
  N= 2048 ms=   46.93  ms/N^2(us)=11187.9
  N= 4096 ms=  178.94  ms/N^2(us)=10665.7
  ms/N^2 spread across N: 1.43x   (1.0x = exactly quadratic)
```
二次模型在 4 个 decade 内**偏差 1.43×**，且偏差方向是「小 N 更贵」——固定开销摊薄。
折算吞吐 16.9/17.9/22.9/24.0 GFLOP/s（FLOPs 记 2·N²·D·2：QK + 归一化归约），
单核 fp32 峰值约 50–60 GFLOP/s，即 reference 跑到峰值的 30–48%，**没有数量级富余**。
这条是本项目「代价模型可信」的最强证据：拿 ms/N² 当常数做外推，误差 <1.5×。

### 1.4 若真要 100×：把问题换成「允许多少误差」，实测精度-速度曲线

把 block mass 的组合写成「对 query 行的均值」，则只算 f 比例的 query 行即可无偏估计，
工作量 ×f、误差 ∝ 1/√(f·N)·√(1−f)（有限总体修正）。实测（N=1024、D=64、block=64、300 次重抽）：

| f（工作量倍数） | 2.0× | 4.0× | 16× | **100×** |
|---|---|---|---|---|
| 实测相对 L2 误差（中位） | 2.44% | 4.20% | 9.56% | **26.74%** |
| 模型 √((1−f)·var/n)/‖mean‖ | 2.97% | 5.15% | 11.51% | 29.94% |
| 实测/模型 | 0.82 | 0.82 | 0.83 | 0.89 |

**模型对实测的偏差 ≤18%，且恒为保守（实测更小，因为是中位数 vs RMS）。**
结论：100× 在数学上拿得到，代价是 block-mass 向量本身 **26.7% 的相对误差**；
误差要压到 1% 需要 f≈1，即**零倍数**。所以「100×」这个问题在本项目里必须改写成
「误差约束下能到多少倍」——这才是能立项的口径。

### 1.5 kernel 侧的 roofline（未实测，只用 README 的 T4 数字推算）

`src/kvblockmass/triton_kernel.py:83`、`:122` 两处都用
`tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")`——**`ieee` 关掉了 TF32/tensor core**，
而 kernel 是两趟（`:66-67` 第 1 趟求 m/l，`:122` 第 2 趟重算分数），等于 QK 做两遍。
N=8192、D=128 时 FLOP ≈ 2·8192²·128·2(两趟) = 34.4 GFLOP；T4 fp32 峰值 8.1 TFLOP/s →
**理论下界 4.2 ms**，而 README 实测 **89.76 ms**，即 **21× off**。
访存侧：每 program 读 k 两遍，总流量 ≈ 1 GiB / 320 GB/s ≈ 3.3 ms 下界。
两个下界都远低于实测 → 瓶颈不是带宽也不是算力，而是 **ieee 精度的 tl.dot + 两趟 + 16 桶原子加**。
100× 的路线因此很具体：单趟 online-softmax + fp16/TF32 `tl.dot` + 去原子加（per-program 归约）；
但仓库的对外承诺是「bit-identical to reference」（`tests/test_triton.py` 有对应断言），
**换精度就等于换产品定义**，不能当优化偷着做。

**第①节裁决：不采纳「100×」目标本身。** 采纳其中可验收的三条：
(1) 把 README 的 2.4–2.8× 改成可复跑出处并附本机 1.86×；
(2) 把 1.4 的「误差-速度」表落成 `bench/bench_query_subsample.py`；
(3) kernel 侧给出「fp32-exact 上限 ≈2.2–2.8×、fp16 上限 ≈21×」的明确档位表。

---

## 第 2 节 · 能不能删掉一半代码而功能不减

### 2.1 先证「功能没少」的基线（改动前）

```
$ OMP_NUM_THREADS=1 python3 -m pytest tests/ -q --ignore=tests/test_triton.py   # 单核 CPU，GPU 用例按护栏排除
56 passed in 7.26s
$ OMP_NUM_THREADS=1 python3 eval/run_cases.py
20/20 cases passed
```
（`tests/test_triton.py` 需 CUDA，本机禁 GPU，本次不打勾；这是**未覆盖**，不是通过。）

### 2.2 真实代码量（`wc -l` 实测）

| 区域 | 文件数 | 行数 |
|---|---|---|
| `src/kvblockmass/` | 7 | **1002** |
| `tests/` | 18 | **1397** |
| `kaggle/` | 2 | 557 |
| `bench/` | 2 | 231 |
| `eval/` | 1 | 160 |
| `examples/` | 1 | 51 |
| 全部 `*.py` | 58 | **3443** |

### 2.3 真能删的：59 行重复 + 3 个死函数 + 1 个死参数

用 AST 归一化（去 docstring、比对语法树）扫 32 个源文件：

```
  files scanned=32 top-level defs=125 duplicate groups=2
    kaggle/kernel_selfcontained.py:block_mass_naive(50L) | tests/naive.py:block_mass_naive(50L)
    kaggle/kernel_selfcontained.py:_expand_kv_heads(9L)  | src/kvblockmass/reference.py:_expand_kv_heads(9L)
  duplicated lines total = 59
```
死代码（全仓出现次数 = 定义本身一次）：

```
  _weights    src/kvblockmass/certificate.py:70  uses=1
  n_expected  src/kvblockmass/evict.py:56        uses=1   # 恰好就是「预算实际花了多少」这个 API，却没人用
  n_kept      src/kvblockmass/evict.py:60        uses=1
  n_q_blocks  src/kvblockmass/triton_kernel.py:26 形参，注释写「grid dim 0 size」但传进来的是 num_blocks，且从未使用
```

### 2.4 裁决：**做不到 −50%，能做到 −2.3%**

可安全删除上限 = 59（重复）+ ~20（死代码）= **约 80 行 / 3443 = 2.3%**。
理由（每条都有上表支撑，不是估计）：
- `tests/` 占 1397 行（40%），题面禁止「删测试凑数」；
- `kaggle/kernel_selfcontained.py`（557 行）自称 self-contained 是为了能在 Kaggle 无 pip 环境单文件跑
  （`kaggle/kernel_selfcontained.py:403-407` 用 `_register/_kvbm_naive` 生成模块），删掉它 = 删功能；
- `certificate.py`(152) / `triton_kernel.py`(196) / `eval/run_cases.py`(160) 是「论文主张」本身（证书、kernel 加速、20 条口径用例），删任一项都不是「保功能」；
- 去重只能靠 `kaggle/` 改成 `import`，但那就破坏了 self-contained 的前提——**这是功能取舍，不是冗余**。

要真 −50% 只有一条路：把 `kaggle/` 与 `tests/naive.py` 合并成「生成式单文件」
（脚本从 `tests/naive.py` 拼出 kaggle 文件）。效果是 59 行副本 → 0，但多一个生成脚本，
净收益 ≈ 0。**结论：这一条不采纳，理由是本项目没有可删的结构冗余。**

---

## 第 3 节 · 边界与漏洞（每条：`path:line` + 可复现命令）

枚举方法：按题面的六类逐类过一遍——输入域、并发、失败注入、资源上限、时序、权限。
本项目是纯函数库（无 IO/并发/权限面），所以重点在**输入域**与**数值边界**，
另加一条静态的**内存/索引边界**（kernel）。逐类结论如下。

### 3.1 真漏洞：`reference.py` 的 O(N²) 掩码（已修，commit `5ff454b`）

`src/kvblockmass/reference.py:83`（旧）`keep = torch.ones(N, N, dtype=torch.bool, device=q.device)`
+ `:85` `keep = torch.tril(keep)`：**模块 docstring 第 12–14 行自己写「peak memory is O(B·H·chunk·N)」，
实现却在循环外先分配 N×N 布尔掩码，且 tril 再复制一份 = 2 字节/token**。N=32768 时 1 GiB。

复现（`/tmp/fq/kvbm_memprobe.py`，测进程 peak RSS 增量，B=H=1、D=8、causal、chunk=256）：

| N | 改前 peak Δ | 改后 peak Δ |
|---|---|---|
| 1024 | 16.0 MiB | 14.9 MiB |
| 2048 | 32.1 MiB | 28.2 MiB |
| 4096 | 55.5 MiB | 39.5 MiB |
| 8192 | **141.2 MiB** | **74.5 MiB** |

归因证据（隔离测 `torch.ones(N,N,bool)+torch.tril` 自身增量）：
```
N=  2048 ones+tril delta=     9.5 MiB (2*N^2/2^20=8.0 MiB)
N=  4096 ones+tril delta=    33.7 MiB (2*N^2/2^20=32.0 MiB)
N=  8192 ones+tril delta=   129.4 MiB (2*N^2/2^20=128.0 MiB)
```
**修法**：掩码移进 chunk 循环，按 `[C, n_lim]` 现算（`src/kvblockmass/reference.py:34-60` 的 `_chunk_keep`），
causal 用列下标比较、调用方传入的 `[N,N]` 掩码仍是切片不复制。
**验证**：与 naive oracle 的 fp64 逐桶比对（N=200/257/128，block=64/37/16，5 种掩码组合，
`skip-vs-naive ≤ 3.41e-13`，`causal_skip` 开/关 `max|diff| = 0.00e+00` 即 bit-identical），
并新增回归测试 `tests/test_reference.py:218` `test_keep_mask_never_materialises_an_N_by_N_tensor`——
它在旧代码上**必红**（`AssertionError: torch.tril over an [N, N] mask`，实测 1 failed），新代码上绿。

### 3.2 真漏洞：`design_from_scores` 对非有限分数静默产出 nan（已修，commit `884ac73`）

```
$ OMP_NUM_THREADS=1 python3 -c "..."   # 见下
  scores with inf  -> [nan, 1e-06, 1e-06]
  scores with nan  -> [nan, nan, nan]
```
原因：`src/kvblockmass/evict.py:155-162` 的 `total = weights.sum()` 若为 inf，则 `weights/total = inf/inf = nan`，
nan 再经 `hajek_log_offsets` 进 logits 与输出（`src/kvblockmass/evict.py:181-190` 只校验 `pi<=0`）。
输入域校验（`evict.py:127-135`）已管形状/非负/eps，**漏了有限性**。
**修法**：`evict.py:132-135` 加 `torch.isfinite` 校验，报 `scores must be finite (got inf/nan)`。
**验证**：`tests/test_evict.py` `test_design_rejects_non_finite_scores`（旧代码 DID NOT RAISE，实测红）。

### 3.3 真漏洞：`error_certificate` 三种输入静默给出 nan / 过紧半径（已修，commit `884ac73`）

```
  cert: keep with pi=0  -> nan          # a[kept]/pi 除零
  cert: nan values      -> nan
  cert: all-False keep  -> ValueError: retained set is empty — no estimate is computable   # 这一条本来就有守卫
```
第三类更隐蔽：`certainty=True` 但 `pi<1` 时，`src/kvblockmass/certificate.py:134` 的
`tail = (~certainty) & kept` 会把该项的 `(1-pi)/pi` 方差项**整项跳过**，半径**静默变紧**（over-optimistic certificate）。
**修法**：`certificate.py:114-132` 三处守卫（keep 上 `pi>0`、`certainty` 上 `pi==1`±1e-9、inputs 有限）。
**验证**：`tests/test_certificate.py` `test_certificate_rejects_a_design_it_cannot_certify` 三条断言全红于旧代码。

### 3.4 真漏洞（静态，未修）：triton kernel 的 `atomic_add` 可写越界

`src/kvblockmass/triton_kernel.py:145`
```python
tl.atomic_add(MASS + bucket, tl.sum(p, axis=0))
```
`bucket = offs_n // kv_block_size` 覆盖**整块** BLOCK_N 个 lane（含 `col_valid=False` 的补齐 lane），
而 `MASS` 只有 `num_blocks = ceil(N/kv_block_size)` 个元素。当
`kv_block_size < BLOCK_N` 且 `N % BLOCK_N != 0` 时，最后一个 key tile 的下标会越界：
N=600、block_size=16、BLOCK_N=64 → `num_blocks = 38`，最大 `bucket = 639//16 = 39 ≥ 38`。
被越界写入的值恒为 0.0（那些 lane 的 p=0），所以**结果不会错，但会写坏相邻内存**（原子加，写穿）。
默认 `block_size=64=BLOCK_N` 不触发，因此现有测试全绿——这正是「静默」的部分。
**一行修法**（kernel 第 8 个参数 `n_q_blocks` 实际传的就是 `num_blocks`，但目前完全没用过）：
```python
tl.atomic_add(MASS + bucket, tl.sum(p, axis=0), mask=bucket < num_blocks)
```
**为什么不修**：要验证必须跑 GPU（`tests/test_triton.py` 需 CUDA），本机禁 GPU；
改了没跑过等于把风险从「已知越界」换成「未知是否越界」。留给有 GPU 的环境，附一段可复现的
索引推演（纯 Python，无需 GPU）：
```python
N, bs, BLOCK_N = 600, 16, 64
nb = -(-N // bs); worst = (-(-N // BLOCK_N) * BLOCK_N - 1) // bs
print(nb, worst, worst >= nb)     # 38 39 True  -> 越界
```

### 3.5 边界问题：`audit_layout` 的 `nominal_fraction` 可 >1，与自身钳位不一致

`src/kvblockmass/budget.py:88` 的 `bytes_ragged` 用 `min(kept_per_head, seq_len)` 钳位，
但 `:151` 的 `nominal_fraction=kept_per_head / layout.seq_len` **不钳位**：
```
(b) kept_per_head= 100 -> {'nominal_frac': 1.5625, 'as_stored_frac': 1.0005,
                           'enforced_frac': 1.0005, 'holds_full_cache': True, 'nominal_is_enforced': False}
```
即预算表会印出「宣称 156% 的缓存」，同时 `holds_full_cache=True`。不崩但表会自相矛盾，
且 `:117` 的 `> 0.95` 是裸魔数（题面要求「判据」时要指得出为什么 5%）。
**不修**：这是报表口径选择（`nominal` 的表意是「策略自称」，钳位会掩盖策略本身超预算的事实），
改语义要动 4 处测试断言（`tests/test_budget.py:41-95`）。**建议**：`as_row()` 里加一个
`nominal_clipped` 字段而不是改 `nominal_fraction`。

### 3.6 边界问题：`design_from_scores` 在重尾分数下静默少花预算（真缺陷，未修，第④节详述）

`src/kvblockmass/evict.py:162` `pi_tail = torch.clamp(tail_budget * weights / total, eps, 1.0)`：
钳到 1 后 `Σπ ≤ m`，重尾时远小于 m。实测（N=64、m=8、`scores[0]=1000` 其余 1，2000 次抽样）：
```
(a) m=8 heavy tail: sum(pi)=1.4741 pi.max=1.0000 E[kept]=1.477 range 1..6
    uniform     : sum(pi)=8.0000 E[kept]=8.024
```
即**只花了 18% 的预算**；同一 docstring（`:110`）却写「tail_budget: expected number of retained
tail tokens (m)」。死函数 `n_expected()`（`evict.py:56`）恰好就是能暴露这件事的 API，但没人调用。

### 3.7 逐类「查了但没有」的结论（题面要求：真没有也要给方法+结论）

| 类别 | 查法 | 结论 |
|---|---|---|
| 输入域（形状/负值/eps/delta） | 直接调 API 打边界：N=0、`query_chunk=0`、`block_size>N`、`tail_budget=0/>N`、空 scores | 全部**响亮失败或退化为合法值**：`query_chunk=0 → ValueError: range() arg 3 must not be zero`；`N=0 → mass.shape=torch.Size([0])`；`block_size>N → torch.Size([1])`；`tail_budget=0 → 全不采`；`tail_budget>N → Σπ=8.0`（钳到 N）。无静默错值 |
| 失败注入 | 非有限输入、`pi=0`、`certainty/pi` 不一致 | 见 3.2/3.3，**修前全静默**，修后 ValueError |
| 资源上限 | N 从 1024→8192 的 peak RSS 阶梯 | 修前 2 字节/token 的隐藏 O(N²)；修后 74.5 MiB @N=8192（其中 8 MiB 是 chunk 的 score 缓冲） |
| 并发 | grep 全仓 `threading\|multiprocessing\|async` | 无共享状态（纯函数 + 调用方传入 generator），无并发面 |
| 时序 | grep `time\|datetime\|random`（除显式 generator） | 唯一随机源是调用方传入的 `generator`（`evict.py:169`），可复现；无墙钟依赖 |
| 权限 | grep `open(\|requests\|subprocess\|os.environ` | 库代码无 IO；`eval/run_cases.py` 只读 `eval/cases.jsonl` |

---

## 第 4 节 · 假设无限时间，重审方案（最贵的那个决定 + 回滚点）

**最贵的决定：`evict.py:162` 那一条 `clamp(m·w/Σw, eps, 1)`。**

它同时定义了四件事：(1) 每个 token 的入样概率 π；(2) 期望保留量 E[kept]；
(3) `certificate.py` 里所有 `(1-π)/π` 方差项的系数；(4) 论文/README 里所有「同样预算下质量」曲线的横轴。
一旦它错，上面四个数**一起**错，而且是同方向错——这正是最难发现的错误类型。

现在它错在重尾区（3.6 实测 E[kept]=1.477 vs 预算 8）。**为什么这会改变结论而不是噪声**：
KV eviction 研究的整个卖点是「少数 token 吃掉大部分注意力」（H2O/SnapKV 的前提），
而**恰恰在这个分布上**，`π ∝ w` 的线性分配会撞上 π=1 的天花板，于是策略在最该用预算的地方花不出去；
均匀分数时（`Σπ=8.000`）反而正常。也就是说，**基准越像真实工作负载，偏差越大**。

**正确做法（水填充 / water-filling）**：解 λ 使 `Σ min(1, λ·w_i) = m`，再取 `π_i = min(1, λ·w_i)`。
不是我拍脑袋——它就是「π≤1 约束下的预算守恒」的唯一解，而现有实现用 `λ = m/Σw` 只是**无约束解**。
验证（同一分数、同一取样方式、2000 次抽样，脚本只做探针未入库）：
```
  current clamp(): sum(pi)=1.4741  E[kept]=1.477
  water-filling  : sum(pi)=8.0000  E[kept]=7.972  (budget 8)
```

**为什么不现在改**：改 π 会改变 `certificate` 的 V̂ 与半径，进而改变 README/paper 的
「覆盖率/紧度」表格与 Kaggle 上的全部数字——这是**科学结论改动**，不是 bugfix；
且覆盖率证据需要重跑 `tests/test_certificate.py` 的抽样统计（单核 CPU 约数分钟，本次护栏下不跑）。
**回滚点**：`src/kvblockmass/evict.py:149-165`（π 构造）与 `:167-170`（抽样），
外加 `certificate.py:134-147`（tail 项）。回滚 = 恢复这 20 行，其余代码与测试无需动
（测试断言的是不变量：π∈[eps,1]、π 与 keep 一致、E 落入区间，不锁死具体数值——已核 `tests/test_evict.py`）。
**迁移成本**：`eval/run_cases.py` 20 条秒级；`tests/` 58 条秒级；README 表格需重测；
Kaggle 的 T4 数字需 GPU（本机没有，**这是唯一真正的阻塞**）。

**同类问题（同一决定的另一面）**：`top_slice` 参数（`evict.py:101,143-144`）本质是**人工近似**
水填充——把得分最高的若干 token 强行塞进 certainty 集。也就是说作者已经意识到天花板问题，
但把它做成了调用方要手调的旋钮，而不是自动解。无限时间下的正解：`top_slice=None` 时自动取
水填充解出的那批 π=1 的 token，让旋钮消失。

**区分「真该改」与「只是更优雅」**：
- 真该改：π 的水填充（改了才有正确的预算语义）；`n_expected()` 接进 `audit`/`eval` 做断言（现在死着）。
- 只是更优雅：`reference` 的 chunk 掩码（已改，是内存正确性不是优雅）；`_chunk_keep` 的向量化风格。

---

## 第 5 节 · 顶级工程师会怎么打磨（每条：现状证据 → 改法 → 验证）

1. **README 的数字与实际脱钩**。证据：README 说 causal_skip 是 2.36×/2.86× 并称「稳定结论」，
   本机实测 1.86×（N=4096）。改法：`bench/` 结果落 JSON（含 commit、机器、torch 版本），
   README 只引用 JSON，并加一条测试断言「README 里的数字 ∈ 最近一次 JSON」。
   验证：故意改 README 一个数字 → 测试必须红（非空性反证）。
2. **GPU 路径无人复核**（3.4 越界就是这样漏掉的）。改法：`tests/test_triton.py` 加一条
   `block_size < BLOCK_N 且 N % BLOCK_N != 0` 的用例（N=600, block=16），它会先红。
   验证：无 GPU 时 skip 且**打印 skip 原因**，CI 有 GPU 时红→绿。
3. **`n_q_blocks` 形参名实不符**（`triton_kernel.py:26`，注释「grid dim 0 size」，
   实传 `num_blocks`，且从未使用）。改法：改名 `n_blocks` 并用于 3.4 的 mask。
4. **死 API 就是没有的 API**：`evict.py:56 n_expected()`、`certificate.py:70 _weights()`。
   改法：前者接进 `audit_layout`/`eval` 当断言（E[kept] 必须 ∈ [m·0.9, m]），后者删。
   验证：重尾用例下该断言**必须红**——它会把 3.6 变成 CI 能抓的缺陷，而不是本报告里的一段文字。
5. **`holds_full_cache` 的 0.95 魔法数**（`budget.py:117`）。改法：常量提为
   `FULL_CACHE_TOLERANCE = 0.05` 并在 docstring 写清依据（论文里 mask-over-dense 的判定阈值）。
   验证：`tests/test_budget.py` 边界 0.94/0.95/0.96 三点断言。
6. **`eval/cases.jsonl` 只跑通了 CPU 路径**。证据：本次 `20/20 cases passed` 全在 CPU；
   `tests/test_triton.py` 被排除。改法：`run_cases.py --device cuda` 分档，报告里分开计分，
   避免「20/20」掩盖 GPU 路径未验证。

---

## 待办清单（按优先级，含判据）

| P | 事项 | 判据（怎么算做完） | 成本 |
|---|---|---|---|
| P0 | π 改水填充（3.6/第④节），`evict.py:149-165` | 重尾用例下 `E[kept] ∈ [0.9m, m]`；`tests/test_evict.py` 全绿；证书覆盖率统计不退化 | 30–60 min（CPU 可做完，除 Kaggle 复测） |
| P0 | kernel 越界加 mask（3.4），`triton_kernel.py:145` | N=600/block=16 用例由红转绿；`compute-sanitizer` 无 OOB | 需 GPU，本机阻塞 |
| P1 | `n_expected()` 接断言（死 API 复活） | 重尾用例断言必须红（先证门能红） | 15 min |
| P1 | README 数字改引用 JSON + 反证测试 | 手改 README 数字 → 测试红 | 20 min |
| P2 | `budget.as_row()` 加 `nominal_clipped`（3.5） | 新字段在 kept>seq_len 时为 True | 10 min |
| P2 | 死代码清理（`_weights`、`n_kept`）+ 去重 59 行 | `pytest` 全绿；`wc -l` 净减 ≥ 60 | 20 min |
| P2 | `bench/bench_query_subsample.py`（1.4 的表格脚本化） | 产出与本节表格同量级的 4 行数据 | 30 min |

## 本次已落地（可复核）

| commit | 内容 | 验证输出 |
|---|---|---|
| `5ff454b` | reference 掩码按 chunk 造，去掉隐藏 O(N²) | 58 passed；peak Δ 141.2→74.5 MiB @N=8192；与 naive ≤3.41e-13 |
| `884ac73` | evict/certificate 三处静默 nan/过紧半径守卫 | 两条新测试旧代码必红、新代码绿；`eval 20/20` |

未提交：其余发现均为「报告 + 修法 + 判据」，未改代码（理由见各节）。
