# 人物年龄估计工程与标注评测

公开接口契约见 README 的“图片人物年龄估计”。本文供部署与离线评测使用。

## 模型与推理配置

生产链路使用固定 YOLOv8x person/face 和官方 MiVOLO v2。检测框经一对一人物关联，
人脸和人体属于同一人物时合并。估龄使用可用的人脸、人体或联合输入。
检测默认分数为 0.4，人脸面积比例门槛为 1.5%，人体面积比例门槛为 10%。
人物的任一检测对象达到门槛即可参与估龄，小目标仍返回位置及空年龄。
人体裁剪短边不足 50px 或屏蔽遮挡后可用比例不足 0.4 时无法用于估龄。

`SONAKIT_AGE_ESTIMATION_CONFIG_PATH` 指向启动时加载的 JSON 文件，字段为
`min_detection_score`、`min_face_area_ratio`、`min_person_area_ratio`。
`SONAKIT_AGE_MODEL_DIR` 可指定经固定清单校验的本地模型目录。
服务内部记录模型和配置摘要供评测追溯。每张图片最多关联 256 个检测对象、
估计 32 个符合范围的人物，超限返回 `422/age_estimation_limit_exceeded`。

HTTP 推理按检测和估龄分阶段申请资源。检测结束后只保留 RGB 像素预算并释放 CPU，
估龄每批最多 2 人，根据剩余内存自动缩小到 1 人。每批估龄工作区按每人 128 MiB
预留，并单独计入裁剪临时缓冲。批次之间重新排队，保留 FIFO 和有界插队规则。
截止时间判断同时考虑当前批次和整张图剩余人物工作量，实际耗时学习只统计当前批次。

模型权重及输入使用 `channels_last` 内存布局，保持官方预处理、FP32 和缺失模态表示。
每个人物的原始裁剪立即转为固定尺寸张量，原始裁剪在处理下一人前释放。
断连后等待正在运行的批次退出，再停止后续批次并释放预算。

```bash
uv sync --python 3.11 --frozen --all-groups
uv run python scripts/download_age_models.py
uv run --group model-export python scripts/export_age_detector.py \
  --directory src/sonakit/capabilities/image_age_estimation/assets \
  --manifest src/sonakit/capabilities/image_age_estimation/assets/manifest.json
```

Docker 自动下载并核验固定权重，在断网步骤导出动态 ONNX 并校验摘要。
运行时通过固定源码、本地 Safetensors 和严格参数匹配加载模型。
模型、处理器及源码的大小、SHA-256 和来源见资产 manifest。

## 标注与数据分区

UTF-8 JSONL 每行描述一张照片，示例中的身份和年龄仅为格式占位。

```json
{"image":"calibration/one.jpg","split":"calibration","people":[{"identity":"p001","age":14,"box":[96,120,54,62],"conditions":{"lighting":"dim","occlusion":"none"}}],"groups":{"device":"ios"}}
{"image":"holdout/two.jpg","split":"holdout","people":[{"identity":"p002","age":22,"box":null}],"groups":{"device":"android"}}
```

`image` 相对标注文件目录解析。`people` 列出全部人物，填写拍摄时真实年龄及稳定匿名
身份，年龄未知填 `null`。评测标签的 `box` 使用方向校正后原图的人脸像素框
`[x,y,width,height]`，人脸不可见时填 `null`。主体外的小人物也进入标注。
该标注框与公开接口归一化人物框具有不同用途。

按人物及共同出现的照片划分 `calibration` 和 `holdout`，脚本检查共享身份及相同图片
字节。人工还应隔离连拍、转码及裁剪版本。覆盖不同年龄段、单人及多人、纯人体、
遮挡、小目标、曝光与设备，并记录每组独立身份数。

## 评测命令与指标

```bash
uv run python scripts/evaluate_age.py labels.jsonl --split calibration > baseline.json
uv run python scripts/evaluate_age.py labels.jsonl --split holdout \
  --calibration-report baseline.json > holdout.json
```

`--policy` 可指定检测范围配置。先确定年龄误差、检测召回、估龄覆盖和性能验收标准，
再冻结配置并使用独立测试集验证。选定报告绑定数据集、模型、配置、预算及指标摘要。

| 指标 | 定义 |
| --- | --- |
| `mae_years` | 一对一匹配成功且具有真实年龄和估计年龄的人物，年龄绝对误差的均值 |
| `absolute_error_p90_years` | 上述人物年龄绝对误差的第 90 百分位 |
| `request_failure` | 所有图片中的请求错误比例 |
| `zero_evaluated_person` | 所有图片中成功返回但估龄人数为零的比例 |
| `estimation_completed` | 请求处理完成的比例 |
| 人脸检测召回 | 全部检出人脸与可见标注框一对一匹配，IoU 至少 0.50 |
| 匹配后估龄覆盖 | 已匹配人脸实际取得人物估龄的比例，按尺寸与拍摄条件分组 |
| 跳过原因 | 内部汇总面积门槛与无可用裁剪的情况 |

误差指标同时报告参与统计的人数，覆盖率与召回率包含跳过目标。
当前标签通过人脸框匹配，纯人体人物的估龄误差仍需补充人体标注及评测。
无拍摄时真实年龄的素材用于功能回归及输出分布检查。
