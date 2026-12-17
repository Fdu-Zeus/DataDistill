# P0 复核指南

工作目录为 `/opt/dataagent-opd`。以下命令均在该目录下执行，限 Linux x86_64、Python 3.11、当前 8 卡容器。先检查剩余预算和 `runtime_budget.json` 的窗口状态。目录不包含公开发布的凭证，执行期间不需要 API Key。项目为独立目录，父级其他项目无需修改。

## 在现有服务器复查

```bash
umask 077
python scripts/budget.py show
python scripts/metadata_audit.py --root upstream --manifest manifests/data.json
timeout 45 env -i PATH=/opt/conda/bin:/usr/bin:/bin LC_ALL=C.UTF-8 OPENBLAS_NUM_THREADS=1 /opt/conda/bin/python -IB scripts/env_probe.py
bash scripts/check_runtime.sh
```

第一条命令会刷新账本的更新时间。数据脚本只投影必要元数据和用于计算重复率的问题列。测试答案、评分参数和指令不参与统计。环境脚本仅支持写死的三段代码，要求有 chroot、setuid 和 seccomp 能力。它不是供模型调用的服务。请勿传入自行生成的代码。模拟检查的 420 只表示 CSV 行数。

## 重建依赖和输入

- `upstream/trl.zip` 是固定 SHA 的官方源包。实际加载 `upstream/trl-89c004d654083c4df565d0bb6200c5a31dcf4d60/trl`。程序显式断言导入位置。未安装 PyPI 的另一个 TRL。OpenEnv 的环境子目录来自 `upstream/openenv_selected.zip`，Git blob 在 `upstream/openenv_sources.json`。已提取源码逐文件哈希在 `manifests/source_files.json`。
- `cache/Qwen3.5-{2B,9B}` 存放权重。以 `manifests/{2B,9B}.json` 的 HF commit、LFS SHA-256 和 Git blob 为基准。`runs/p0/Qwen3.5-*_ms.json` 提供 ModelScope 下载路径和 SHA-256。运行 `python scripts/fetch_models.py` 会先校验已经存在的文件，缺失文件才下载。下载重试可能访问 master，但校验标准不变。不要把其他来源的同名目录直接当作已通过验证。
- 数据三个 Parquet 由可直连 HF 的机器按 `manifests/data.json` 中的 `sha` 和 `siblings[].rfilename` 从 `https://huggingface.co/datasets/FineEnvs/SmolDataEnvs/resolve/<sha>/<rfilename>` 下载，统一放在 `upstream/`，不保留 `data/` 前缀。重跑元数据脚本会校验大小与哈希。同样在可访问公共 bucket 的机器用 `python scripts/fetch_fixture.py --root upstream --manifest manifests/data.json --dest upstream/p0_fixture` 获取固定输入。依赖 requests 与 pyarrow。
- `.runtime` 指向本容器的私有临时目录。容器重建后需要恢复。持久化清单 `manifests/constraints.txt`、`manifests/wheels.json` 和 `manifests/runtime.txt` 分别记录依赖解析、wheel SHA-256 和安装结果。不要把失败的 `.venv` 或临时兼容性测试用的 `.probe` 用作训练环境。首轮慢速安装和辅助探针保留作故障证据。
- 仅在重建时，在无同名旧链接的新工作区用以下命令安装。若旧链接已失效，先确认它只指向本项目的已失效临时目录。保持 `runs/p0/` 的首次记录，重建另存日志。公共 wheel 使用 TLS 并与 PyPI 官方发布哈希比对。

```bash
python -m pip --isolated install --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple --target .bootstrap uv==0.9.22
python scripts/verified_wheels.py
export UV_CACHE_DIR="$(readlink -f cache/local_wheels)/uv"
.bootstrap/bin/uv venv --python /opt/conda/bin/python "$(readlink -f cache/local_wheels)/p0"
ln -s "$(readlink -f cache/local_wheels)/p0" .runtime
.bootstrap/bin/uv pip install --python .runtime/bin/python --no-index --only-binary=:all: --find-links cache/local_wheels -r manifests/constraints.txt
.bootstrap/bin/uv pip check --python .runtime/bin/python
```

## 有界硬件探针

下面会占用 GPU。仅在本次审计已关闭、没有未结算作业且仍有预算时另开窗口。单机回环地址随机空闲端口，默认禁用远程模型代码。首次失败版本保存在 `runs/p0/*initial.py`。两模型在探针中的显式多卡放置只验证可加载性。

```bash
set -euo pipefail
python scripts/budget.py open
trap 'python scripts/budget.py close' EXIT
python scripts/budget.py nccl --python /opt/conda/bin/python
python scripts/budget.py nccl --python .runtime/bin/python
python scripts/budget.py together --python .runtime/bin/python
```

探针重跑前请归档上一次的 `runs/p0/probe_both.json`，避免覆盖。每项由外层预算和子进程超时共同限制。探针脚本只允许固定诊断任务，未接入 P3。全局步数、优化器状态、回滚以及跨阶段计费需在 P2 单独验证。本次没有正式训练命令或测试集推理命令。


## 桶元数据和跨来源核验

在可以匿名访问 HF 的审计端，把上述三份校验过的 Parquet 和 manifests/data.json 放在同一工作目录，当前目录运行以下命令。脚本通过自身路径导入同一 scripts 目录的辅助模块。保存的 P0 快照勿覆盖。接口返回状态可能随时间变化。

```bash
python /path/to/DataAgent-OPD/scripts/bucket_metadata.py > bucket_recheck.json
python /path/to/DataAgent-OPD/scripts/cross_hashes.py > cross_recheck.json
```

P0 的 SHA-256 只复核两个跨来源碰撞组的 6 份原始文件及固定训练输入。受限网络下不能用未返回的路径推断文件为空。不要对含测试信息的命令启用跟踪输出。

## 版本归档

服务器没有 Git CLI。离线源码提交保存在 p0-source.bundle 与 source_commit.txt，包含脚本、公共哈希清单及复核文档。权重、数据、运行时间、正式验收报告均独立保存。Git 可用时可在其他空目录 git clone p0-source.bundle DataAgent-P0-review。源码包仅用于审查，完整复跑仍需上述上游源码和输入。
