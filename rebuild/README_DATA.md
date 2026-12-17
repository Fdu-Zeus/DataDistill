# P1 数据冻结与核查

## 目录与用途

将 `data_meta.zip` 和全部 `data_files_*.zip` 独立解压至同一目录，不要把各个 ZIP 拼接起来。每个分包的大小和 SHA-256 位于 `packages.json`。原始输入文件的完整地址是 `files/<SHA-256>`。每题的文件名到内容散列的映射保存在 `manifests/data_manifest.json` 的 `tasks` 中，任务键为 `task_id`。其中 `difficulty` 为难度类别，`cluster` 为同源或相同文件连通分量。选参只用 `dev_ids.json`，正式测试只用 `test_ids.json`。

元数据包不包含题面、答案或评分规则。P0 已校验的三份 Parquet 和对应的 `bucket_metadata.json` 由可信控制进程单独持有。分包包含全部 476 份受检输入以支持离线重建，冻结任务实际引用其中 468 份。未被引用的对象仅供数据复审。**不要向模型 worker 挂载文件库或任务表**。按冻结清单将本题所需的内容校验后只读提供，保持原始文件名及字节不变。解析探针的编码、前言判断等不传入提示词。原始文件的许可取决于各自 Kaggle 数据源，分包仅供本项目内部复核使用。

## 重建流程

在隔离的 Python 环境中进入本目录。参考运行版本为 Python 3.11.2、pyarrow 23.0.1、requests 2.32.5、pandas 2.2.3、numpy 1.26.4。设置 `P0` 为已校验的 P0 输入目录，含 `train-00000-of-00001.parquet`、`eval_verified-00000-of-00001.parquet`、`test_verified-00000-of-00001.parquet`、`bucket_metadata.json`。固定任务版本见 `collect_files.py`。文件权限应限制为项目所有者。

```bash
umask 077
python -B collect_files.py --inputs "$P0" --workers 6
python -B freeze.py --inputs "$P0"
python -B package_data.py
```

若本地已有完整的 `files`、`source_files.json`，可跳过下载直接运行第二步。下载受最多 6 路并发和 5 次尝试限制，更新已完成路径的索引，重入时对已保存的文件先核查原始哈希再复用。若同路径的原始字节较已有索引变更，或发现不匹配的 Xet 标识，不会继续冻结。取数不用令牌，保留 TLS 校验。单文件上限为 10 MiB。第三步重新生成独立的 DEFLATE 分包，默认每包上限为 50,000,000 字节。核查已有快照时建议使用独立副本，避免覆盖历史清单。

`source_files.json` 记录待核查路径的文件大小、Xet 标识及原始 SHA-256。`input_checks.json` 记录解析结果，`manifests/exclusions.json` 记录按首个命中原因排除的任务 ID。三组来源隔离、重复问题与原始字节交叉的结果见 `manifests/data_leakage_audit.md`。不同 Python 或 Unicode 版本会反映在清单运行环境记录中，重建时还应比较三份 ID 文件的字节哈希和所有任务映射。

本步骤只核验任务输入结构，不运行模型、工具调用或答案判分。工具执行异常、超时及模型行为在随后的独立阶段记录。
