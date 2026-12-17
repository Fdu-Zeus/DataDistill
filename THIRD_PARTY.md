# 上游代码和数据来源

仓库保留本项目使用的部分上游源码，便于核查损失实现、工具会话与判分规则。上游组件沿用各自的许可。仓库没有为项目原创代码或实验材料另行授予公开分发许可。

| 组件 | 版本与用途 | 仓库内容 |
|---|---|---|
| [OpenEnv](https://github.com/openenv/OpenEnv/tree/00b0ed50fe62a115e7ac6177a0419d2b05faa5f1/envs/data_analysis_env) | `00b0ed50fe62a115e7ac6177a0419d2b05faa5f1`，数据分析环境、答案处理及评分 | [选取的 5 个源文件](upstream/envs/data_analysis_env/) · [BSD 3-Clause](upstream/envs/LICENSE) |
| [TRL](https://github.com/huggingface/trl/tree/89c004d654083c4df565d0bb6200c5a31dcf4d60) | `89c004d654083c4df565d0bb6200c5a31dcf4d60`，分块散度计算与蒸馏实现参照 | [选取的 3 个源文件](upstream/trl-89c004d654083c4df565d0bb6200c5a31dcf4d60/trl/) · [Apache 2.0](upstream/trl-89c004d654083c4df565d0bb6200c5a31dcf4d60/LICENSE) |

上述 8 个文件逐一与固定提交的源包比对。运行时完整选取范围及校验值见 [source_files.json](manifests/source_files.json)。重建工具仅提取清单内的 370 个源文件，并补充 OpenEnv 许可。

## 原始模型与数据

- 学生 [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 与[文件指纹](manifests/2B.json)。
- 教师 [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) 与[文件指纹](manifests/9B.json)。
- [FineEnvs/SmolDataEnvs](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs/tree/ebb06bebbe03350a292385cf42ef4f5d47f5e074) 提供题表。输入文件来源记录见 [bucket_metadata.json](manifests/bucket_metadata.json) 和 [P1 来源清单](runs/p1/source_files.json)，按来源和文件散列构建隔离集合。

权重、原始输入文件、完整题表、参考答案及未脱敏工具输出不随 Git 仓库分发。获取与使用时需分别遵守相应模型、数据源及依赖的许可与访问条件。历史探针与早期方案中的候选资源不一定进入正式训练，实际使用范围以两轮冻结计划和清单为准。
