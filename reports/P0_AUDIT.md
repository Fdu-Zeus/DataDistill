# DataAgent-OPD | P0 可行性审计

**审计范围**　2026-12-15 启动。只检查源码、输入、硬件、环境和前向可行性。P0 没有启动正式训练、优化器更新、付费模型调用或正式测试集推理。计时采用服务器 UTC。原始证据保存在本项目的 `runs/p0/` 和 `manifests/`。

## 1. 决策

**保留 2B 学生和 9B 教师，建议先完成隔离改造再进入真实多轮试验。** 三卡联合前向、八卡基础通信、固定会话和官方 CPU 分块损失检查通过。仍有三项实质风险。完整环境目前不能安全接收任意模型代码。公开分区存在同源、跨来源和改名副本。分片训练尚未验证两模型输出层聚合、优化器状态和多轮同步。现有证据不足以保证四组实验可在 48 小时内完成。此报告不批准 P3。

## 2. 实际服务器与通信

| 项目 | 观察和解释 |
|---|---|
| GPU | 8 个 HAMI 逻辑设备。物理型号 A100-SXM4-80GB，驱动 580.105.08，逐卡报告 20,480 MiB，8 卡之间均为 NV12。首次检查物理利用率 0%–100%，没有独占保证。基础环境各进程设置设备后、集合通信前，CUDA 报告每卡约 19.59 GiB 可用。 |
| CPU / RAM | Ubuntu 22.04.4，Linux 5.10，cgroup v1 的 3,200,000 / 100,000 对应 32 个 CPU 核当量，内存上限 274,877,906,944 B 即 256 GiB。宿主机可见 128 线程、2 TiB，不能据此规划。 |
| 存储 | 工作目录位于共享 CPFS，df 报 64 TiB、约 18 TiB 可用，用户实际配额未独立证明。容器 overlay 约 977 GiB 空闲。`/dev/shm` 64 MiB，需限制多进程张量和环境 IPC。临时依赖若容器销毁需重建。 |
| 工具 | 基础 Conda 仅 base，Python 3.11.9，Torch 2.4.0、CUDA 12.4、NCCL 2.20.5。PATH 中未发现 nvcc、gcc、Git、Docker、Podman、bwrap，未见 Docker socket。不能假设可编译 DeepSpeed、Triton 或 FLA 扩展。 |
| 网络与缓存 | 服务器直连 HF 不可达，镜像多项 502。GitHub API、ModelScope、PyPI 可用。限定深度检查用户项目与常用缓存，仅发现较早的 Qwen2.5 等，未复用其他项目环境。先在可直连侧取得 HF 元数据与源码，服务器按官方指纹核验镜像权重。 |
| 项目边界 | 新建独立 `DataAgent-OPD`，根目录 0700。未修改其他项目、系统 CUDA、基础 Conda 及系统包。未把模型、数据或凭证推向第三方。 |

### 集合通信

1. 基础环境首轮使用 torchrun standalone。HAMI 初始化出现锁等待，rank 1 在等待会合地址 70 秒后报 DistNetworkError。实际进程历时 145.0 秒，退出码 1。错误发生在集合操作前。保留 `nccl.log` 及 `*_initial.py`。
2. 改用 127.0.0.1 和空闲端口，组内等待 240 秒，外层 330 秒。八进程 CUDA 就绪用时 32.13–106.95 秒。每 rank 对 BF16 标量和 16 MiB 数据各做 6 次 all-reduce，逐元素验证为 36。另对 1 MiB/rank 的 all-gather、reduce-scatter 逐元素检查。8/8 通过，进程总耗时 201.98 秒。16 MiB 的每 rank 中位耗时范围 8.09–15.89 ms，去掉第一次后只剩 5 次计时，含各 rank 等待，不能当训练吞吐。退出时 HAMI 仍报锁恢复警告。证据见 `nccl_local.log`。
3. 在最终隔离环境 Torch 2.8.0+cu128 / NCCL 2.27.3 重跑同一脚本，8/8 通过，进程耗时 178.79 秒。CUDA 就绪 33.89–99.82 秒，各 rank 的 16 MiB 中位耗时 7.47–21.63 ms，标量中位耗时却达 525–1,344 ms。启动早期有明显抖动，退出仍有 HAMI 锁警告。见 `nccl_runtime.log`。这些计时包含跨进程等待及共享设备争用，不能仅归因于库版本或通信带宽。P2 需另测长序列、频繁小同步和多轮提前结束。

## 3. 上游实现与偏差

[TRL 示例与固定源码](https://github.com/huggingface/trl/tree/89c004d654083c4df565d0bb6200c5a31dcf4d60/examples/distillation_data_analysis_env) 的版本为 1.21.0.dev0。固定 [OpenEnv v0.15.0](https://github.com/openenv/OpenEnv/tree/00b0ed50fe62a115e7ac6177a0419d2b05faa5f1/envs/data_analysis_env)。本地 `manifests/source_files.json` 记录两者已提取的 370 个文件。TRL 取自含提交号的 GitHub 源码包，OpenEnv 另核对 Git blob。官方训练和评测入口均未直接执行。

| 复核对象 | 本项目需保持或调整的行为 |
|---|---|
| 示例 `distillation_data_analysis_env.py` 约 75–141、211–332 行 | 2B/9B、BF16，关闭思考，vLLM colocate，显存比例 0.25。单卡 micro-batch 4、累积 8、28 步、LR 2e-6、seed 42。示例按每步 32 个任务构造数据，8 卡照抄会改变全局 batch，且多 rank 可能抢同一服务端口 8001。每次工具回复上限 2,000 字符。 |
| [Trainer](https://github.com/huggingface/trl/blob/89c004d654083c4df565d0bb6200c5a31dcf4d60/trl/trainer/distillation_trainer.py) 约 507–617、1292–1306、1458–1658、2186–2208 行 | `environment_factory` 为每个 rollout 提供独立状态，下一批重用时 reset。公开方法可能暴露为工具，只允许 run_python 与 submit_answer。学生原 token 逐轮追加真实工具结果。生成窗口与梯度累积对应，vLLM 按 global_step 同步。需额外记录采样权重版本、同步成功、原始 IDs 和序列边界。 |
| Trainer 1852–1857、1959–2001、2242–2427 行 | 两模型共享实际输入和 attention，去掉最后 hidden 后取末 C 个状态，首个预测位是 prompt_length−1。Prompt 左 pad、completion 右 pad，损失掩码为 completion_mask × tool_mask，归一化用跨 rank 有效 token 总数。环境奖励只记录。工具输出占序列预算，超长回复可能使 episode 结束。 |
| [Config](https://github.com/huggingface/trl/blob/89c004d654083c4df565d0bb6200c5a31dcf4d60/trl/trainer/distillation_config.py#L390-L409) 与 [分块实现](https://github.com/huggingface/trl/blob/89c004d654083c4df565d0bb6200c5a31dcf4d60/trl/kernels/chunked_divergence.py) | 示例未覆盖 beta，默认 1.0，即广义 JSD 的反向 KL 端点，KL(学生‖教师)，T=1，top_p=1，top_k=0。复用官方全词表分块计算。不额外加任务奖励、采样 top-k 教师或自定义散度。教师 eval、无梯度前向，项目仍须显式冻结并验证优化器和哈希。 |
| A1 和 A2 | 官方 `--first-turn` 设 0 个工具轮、长度 2,048。完整轨迹设 9 个工具轮、最多 10 次 assistant 输出、总长 8,192（含 observation）。最后一轮产生的工具调用未必执行。建议按本任务约束统一完整 rollout，在全局有效计数前只对 A1 追加首段学生掩码。保留原始角色掩码，单独记入全程评分成本。该方案与上游首轮开关存在明确偏差，需写入 P3 审批稿。 |
| 评测 | 上游 `evaluate.py` 的选项不是指定的 test_verified，且重试失败可能给零。项目需适配正式分区、按任务保留环境失败、超时、无效输出和真实错误。明确末轮纯文本提取、重复提交、超长输出、评分器 timeout 规则，在测试前冻结。 |

**版本与数值验证**　项目独立运行环境 `.runtime` 为 Torch 2.8.0+cu128、NCCL 2.27.3、Transformers 5.8.1、Accelerate 1.13.0、Datasets 4.8.5、Tokenizers 0.22.2、Hub 1.33.0。76 个 wheel 已按 PyPI 官方 SHA-256 校验，安装清单与约束一致。运行环境在服务器临时盘，清单和离线重建步骤在共享盘。初次通过 CPFS/uv 直接安装速度过低，已停用。备用环境发现 tokenizers 0.23.3 和 Hub 2.7.0 与 Transformers 不兼容。独立环境首次导入 Trainer 时又发现 PyArrow 26.0.1 需要 NumPy 2，现锁定 PyArrow 25.0.1、NumPy 1.26.4。模型探针在修改 PyArrow 之前运行，留有初版 wheel 清单。仅 TRL CPU 验证和最终通信检查使用修正后的依赖。

实测能从指定提交导入 DistillationTrainer。随机 CPU 小张量分别给定 2 和 4 个有效位置，官方分块 loss 与 FP64 直接反向 KL 的绝对误差为 1.91×10⁻⁷ 和 2.77×10⁻⁷，改变已遮蔽位置的教师 hidden 后损失不变。该测试只核对给定掩码的前向语义，实际 rollout 的掩码构造、Triton 反向及跨 rank 归一化仍未验证。见 `runs/p0/trl_cpu{,_v2}.log`。

## 4. 模型、模板与加载

[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 与 [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) 各自完整 revision 见链接和 `manifests/{2B,9B}.json`。19 个所需文件下载并验证用时 178.86 秒。5 个 safetensors 分片均逐字节计算 SHA-256，与官方 LFS 和 ModelScope 清单一致。其他文件按 LFS 或 Git blob 再核验。详见 `manifests/model_files.json`。未启用远程自定义代码。

| 组件 | 学生 2B | 教师 9B |
|---|---:|---:|
| 文本语言模型含词嵌入和输出层，按共享关系去重 | 1,881,825,088 | 8,953,803,264 |
| 视觉相关 | 331,416,576 | 456,010,480 |
| MTP | 60,828,160 | 243,290,624 |
| 权重文件元素合计 | 2,274,069,824 | 9,653,104,368 |
| 纯文本 BF16 权重理论 GiB | 3.505 | 16.678 |

**实测结构**　逐个读取权重文件的张量形状，使用 [Transformers 文本类 Qwen3_5ForCausalLM](https://github.com/huggingface/transformers/blob/v5.8.1/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L1547-L1608) 载入两套语言主干，计数与上表一致。二者 missing / unexpected / mismatched 均为 0。学生语言参数全部允许梯度，教师显式冻结后允许梯度为 0。纯文本前向未载入视觉与 MTP。尚未验证任意参数发生更新。

**模板对齐**　双方 tokenizer.json SHA-256 都是 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`，运行时 get_vocab() 逐项相等，tokenizer 长度 248,077，输出 head 宽度 248,320。不要将两者混用。2B 的默认渲染匹配关闭思考，9B 不匹配。显式 `enable_thinking=False`，给两者同一段包含 run_python 和模拟 KeyError 的 326 token 历史，IDs 一致。模型配置 EOS 和 tokenizer PAD 都为 248044，聊天结束为 248046，生成显式兼容两者。按真实位置屏蔽 padding，不能按 ID 一刀切。P2 须保存训练器实际生效模板哈希并复核 prefix preservation。教师沿学生真实采样 IDs 前向，不重新套教师默认模板。

| 同时驻留的最小加载测试 | 设备 | 加载秒 | 一次前向秒 | 峰值 allocated / reserved（MiB） |
|---|---|---:|---:|---|
| 学生 | 0 | 50.21 | 3.36 | 3,651.90 / 3,682 |
| 教师 | 1、2，按层显式放置 | 139.21 | 1.85 | 8,731.02 / 8,932 及 12,419.03 / 12,812 |

两个模型各输出末 2 位的 [1, 2, 248320] logits，均为有限值。学生额外贪心生成 8 个 token，约 0.52 秒，无工具执行。进程最大 RSS 约 18.67 GiB。以上均为短上下文冷加载诊断，耗时含运行时初始化，不能外推真实 episode、教师能力或训练峰值。见 `runs/p0/{probe_both.json,models_runtime.log,rechecked_sha256.log}`。

## 5. 数据隔离与 B1 来源

[SmolDataEnvs v1.1](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs/tree/ebb06bebbe03350a292385cf42ef4f5d47f5e074) 的 train、eval_verified、test_verified 已在本机和服务器复核 Parquet 大小及 LFS SHA-256，仅读取元数据和用于规范化哈希的问题列。未读取测试答案或评分列。标准 eval 144 / test 250 不纳入正式协议。以下为 `runs/p0/metadata_audit.json` 的实测统计。

| 分区 | 总题 | 来源数 | 与另一分区同来源的题数 |
|---|---:|---:|---|
| train | 5,000 | 471 | 与两 verified 并集同源 1,637，涉及 53 个来源 |
| eval_verified | 61 | 40 | 与 train 同源 50，与 test_verified 同源 23 |
| test_verified | 85 | 53 | 与 train 同源 54，与 eval_verified 同源 29 |

- 分区间无相同 task_id、source_row_id。开发和测试有 13 个共有来源、13 个相同 bucket 文件路径。开发 22 题与测试共路径，另有 1 题同源不同路径。建议保留测试 85，选参仅用开发中跨源隔离的至多 38 题（易 4 / 中 20 / 难 14），完整 61 仅作单独描述，不能参与选参。最终数量按文件内容检查收紧。
- 训练对两 verified 共 68 个路径、1,628 道题。按来源排除 1,637 后，问题经 NFKC、casefold、空白折叠和 SHA-256 又排除 1 道。3,362 道中再去掉空文件列表或不全为 CSV/TSV/JSON 的任务，得 3,248 个候选，391 源、679 路径、3,212 个不同问题，易 897 / 中 1,891 / 难 460。尚未消除训练集内部近重复。
- 进一步通过 HF 匿名 paths-info 查询 792 条路径。两套 verified 的 113 条路径全部存在，训练候选返回 622/679 条，57 条缺失涉及同一任务。限定各输入 0 < 文件大小 ≤ 10 MiB 且全路径可查，训练候选降到 2,704。对照 Xet 标识发现 2 组跨来源副本，影响 35 道训练题及 3 道开发题。对 6 条路径实际下载共 2,338,736 B 并在内存计算 SHA-256。两份 bank.csv 完全相同，另有四个不同文件名的 CSV 完全相同。两组原始字节哈希分别以 `c25bf6ac` 和 `1425d9af` 开头。证据见 `manifests/{bucket_metadata,cross_hashes}.json`。
- 排除后得到 **2,669 题候选上限**，289 个来源、424 条唯一路径，共 405,556,967 B，易 / 中 / 难为 759 / 1,505 / 405。38 道选参候选未发现额外的测试 Xet 交叉。仅对上述 6 条命中路径复验了原始内容，未对全部候选逐文件计算 SHA-256。
- 这些是筛查上界。P1 须对每个文件核对来源、basename、大小、格式、安全文件名与原始字节 SHA-256，按共享文件连通关系复核跨源副本，记录失败或不可用文件，任务确能启动后方可冻结各清单。任何被剔除的任务不得为凑数加入。
- [SmolDataEnvs-sft](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-sft/tree/a9fa95ab5dff4f4522081f7eb003109e56b7a36d) 公开说明为 4,677 条 Bash 轨迹，不能确认来自本项目的 Qwen3.5-9B，也未与 Python 协议重放对齐。B1 应让本地教师在冻结 train 上执行，保存成功且可复验的轨迹，并同时报告失败率和筛选偏差。不得用官方轨迹冒充同一教师。

## 6. 隔离环境和评分安全

[OpenEnv 官方说明](https://github.com/openenv/OpenEnv/blob/00b0ed50fe62a115e7ac6177a0419d2b05faa5f1/envs/data_analysis_env/README.md#sandbox) 与实际代码一致的部分包括独立 UID、环境白名单、seccomp、可选网络 namespace、会话时限与内存限制。官方默认工具调用 30 秒、地址空间 4 GiB、单文件写入上限 64 MiB，home 容量定时检查。服务默认并发 64，TRL 示例请求 96。这不是本机并发能力。旧 Harbor 定义会透传 HF_TOKEN。v1.1 三个 Harbor 套件首尾各抽一项，均未见该传递，但允许联网。未运行这些定义。

**关键风险**　官方任务落盘可读，Python 审计钩子无法单独阻断对宿主机或其他任务的读取。上游 UID 清理逻辑会处理同 UID 的进程和临时文件。禁止在这个共享容器直接启动未经隔离的默认服务。实测 user/net/mount/pid/ipc namespace 可创建，重新挂载 proc 被拒绝。必须使用每任务最小文件系统、独立 UID/进程边界、无网络、无宿主机凭证、只读任务输入，保留超时和容量硬限制。不得将答案、原始 Parquet 或权重目录提供给会话。

**固定代码实测**　独立进程只加载已校验的 train 输入 `0001_170_1170198_qa_3` 的 bird.csv（25,520 B），chroot 内只有只读输入。降至 UID/GID 61373，清空环境和附加组，使用上游 seccomp 拒绝 socket，设置 10 CPU 秒、4 GiB 地址空间、禁止写文件、单进程、20 秒超时。官方 PythonSession 读出 420×12，故意访问不存在的字段后出现真实 KeyError，同会话继续读取行数 420。新会话变量清空，目录已清理。官方 grader 的自设行数一致性检查返回 exact。子进程 CPU 0.56 秒，处理用时约 0.57 秒。没有评测任务正确率。证据见 `runs/p0/env_probe.log`。

仍须验证完整 reset → run_python → submit_answer 服务、并发、网络和跨题拒绝、强制超时、评分器隔离及异常恢复。受控探针不接受任意模型代码。服务器无法直接拉公共 bucket，后续需在可信侧预取、验证并向独立沙盒只读交付。

## 7. 全参数路线与内存

**推荐先测 ZeRO-3**。单卡仅两组 BF16 语言权重就需约 20.18 GiB，超出 20 GiB。学生按参数、梯度、主副本、Adam 两个状态共 16 B/参数的保守静态模型，教师按 2 B/参数，理想八分片约 5.59 GiB/卡。该数值不能作为峰值。教师独立 BF16 head 聚合约 1.89 GiB，学生共享 head 约 0.95 GiB，还要留 FP32 梯度、分块缓冲、激活重算、KV、NCCL、内存碎片和潜在生成副本。示例 vLLM 25% 会额外占用约 5 GiB 预算，不能直接叠加。

- [TRL 的 DeepSpeed 路径](https://github.com/huggingface/trl/blob/89c004d654083c4df565d0bb6200c5a31dcf4d60/trl/models/utils.py#L240-L283) 给教师独立配置，去掉 optimizer 与 scheduler，stage 3 才同时分片。建议先构造训练配置，显式以文本类加载并冻结教师，再传实例，验证每 rank 的 ds_tensor、两头同设备及 forward/backward 聚合峰值。不要把前向探针的异设备 head 接到官方 loss。需要稳定的编译工具链或兼容预编译内核。
- FSDP FULL_SHARD / FSDP2 可作为候选。Trainer 的非 DeepSpeed 分支走 `accelerator.prepare_model(..., evaluation_mode=True)`，不能假定已分片教师。需按 decoder 层再根模块显式分片，检查 DTensor 和两头 full_tensor 聚合，避免整教师瞬时还原。若不适配再考虑 offload，保留 BF16 教师和全参数目标。
- P2 起点建议 micro=1、梯度检查点、极短上下文、受限环境并发。先验证同步生成与遮罩，逐级拉长。多卡不同终止轮次可能在模型聚合时产生 collective 次序分歧，必须测一早停一多轮。vLLM 需要按 global_step 对权重版本和 token 串做核验。没有 LoRA、替换教师或额外算法。
- 首次真实优化器步需记录所有主要层梯度有限性及参数变化，验证教师前后哈希和 optimizer 参数交集为空。分片 checkpoint 要保存模型、优化器、scheduler、RNG、数据游标、累积位置和策略版本，恢复后比对下一步。P0 未做这些实验。

## 8. 实验设计与预算门槛

B0 为原始学生，B1 是同一 9B 的真实成功离线示范，A1 仅首轮监督，A2 全轨迹监督。统一初始学生、种子 42、任务池及顺序、工具协议、轮数、评测解码、提交格式和评分器。评测逐题给出成功数/固定总数及有效分母，环境失败与超时另列，保留共同可评估子集和全量口径。恢复率分母为发生可恢复执行错误的轨迹，分子要求后续有效修正且最终正确。A2 对其他三组记录共同成功、共同失败、改善、退化、成功率差，按底层来源聚类估计不确定性。单种子不外推。

A1/A2 除任务成功率还要并列报告任务曝光、rollout、生成 token、教师实际评分 token、有效 loss token、优化器步数、GPU-hours 和墙钟。额外监督及计算均是可能影响因素。P2 才按真实 episode 均值、P50/P90、工具耗时、保存恢复、独立评估和资源峰值反推共同训练规模。预计总时长应覆盖已花时间、B0、B1 示范与训练、A1、A2、统一正式评测和余量，避免把同一评测或并行阶段重复计费。若预算不够优先等比例缩小共同训练规模，保留四组及测试协议。

### P0 结算与限制

| 探针 | 参与的逻辑卡 | 作业时长（秒） | 结果 |
|---|---:|---:|---|
| 初次 NCCL | 8 | 145.00 | 会合超时 |
| 基础环境 NCCL 重试 | 8 | 201.98 | 通过 |
| 备用环境载入 | 请求 3，未到模型前向 | 50.74 | Hub 版本冲突 |
| 独立环境师生共驻 | 3 | 231.57 | 通过 |
| 最终依赖 NCCL | 8 | 178.79 | 通过，有启动和小消息延时风险 |

从首次 SSH 资源检查到最后探针退出结算，北京时间 2026-12-15 23:31:04 至 12-16 00:02:30，合计 **1,886.488 秒（31 分 26 秒）**。将整个窗口按 8 个分配设备保守计费，包括准备、模型下载约 179 秒、最终依赖首次下载与校验约 501 秒及失败作业等重叠阶段。共 **4.1922 逻辑 GPU-hours**，剩余 170,913.512 秒（约 47 小时 28 分 34 秒）。按各诊断进程时长乘请求卡数上界另计约 1.4036 GPU-hours，已包含在前一数字内，非精确内核活跃时间。实际活跃设备数由成功通信 rank 与加载设备确认，失败进程按申请设备数记上界。最终查询 8 卡均为 0 MiB 占用，未释放平台分配的容器本身。离线整理报告不计 GPU 作业。付费 API 开销 0 美元。

`runtime_budget.json` 记录分阶段窗口、设备、退出码和剩余预算。P0 入口只允许固定诊断，独占文件锁，未对账异常阻止新作业，40 小时预警后拒绝新探针，余量小于 360 秒拒绝启动，最长诊断 330 秒另有退出保护。48 小时和 384 逻辑 GPU-hours 双上限。只有经该入口启动的作业受控，不会终止用户其他作业。P2 必须补齐正式训练运行器的评测预留、定期落盘、临界停止与恢复测试。当前总体预测为 null，未测实际训练吞吐。

**代码归档**　项目代码提交 `3e1ef82de96635924d1582b2d998d2d68222075f`，`p0-source.bundle` 已通过 Git 复核并在服务器验证摘要。复核方法见 `README_REPRODUCTION.md`。代码快照与动态运行账本、报告分开保存。

在以上风险消除前不冻结正式训练规模，不提交虚假的正式实验预算。P1、P2 验收后需另交正式方案并由项目负责人明确批准 P3。
