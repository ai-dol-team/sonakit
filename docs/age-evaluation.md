# 人物年龄筛查标注评测

评测复用生产解码、YOLO 检测、官方人物关联和 MiVOLO 多模态估龄。业务年龄边界
来自 `Settings.minor_age_threshold`，代码默认 18，当前 Compose 配置为 15。
预测和真实年龄标签均以生效边界计算指标，比较前不对估龄四舍五入。

## 标注与数据分区

UTF-8 JSONL 每行描述一张照片，示例中的身份和年龄仅为格式占位：

```json
{"image":"calibration/one.jpg","split":"calibration","people":[{"identity":"p001","age":14,"box":[96,120,54,62],"conditions":{"lighting":"dim","occlusion":"none"}}],"groups":{"device":"ios"}}
{"image":"holdout/two.jpg","split":"holdout","people":[{"identity":"p002","age":22,"box":null}],"groups":{"device":"android"}}
```

`image` 相对标注文件目录解析。`people` 列出全部人物，填写拍摄时真实年龄及稳定匿名
身份；年龄未知填 `null`。`box` 为方向校正后原图人脸框 `[x,y,width,height]`，人脸
不可见时填 `null`，人物仍进入整图风险评测。主体外的小人物也不能从真实标签中删除，
以便量化面积范围过滤带来的整图漏检。

按人物及共同出现的照片划分 `calibration` 和 `holdout`；脚本检查共享身份和相同图片
字节，人工还应隔离连拍、转码及裁剪版本。覆盖生效年龄界线两侧、单人及多人、
纯人体、遮挡、小目标、曝光与不同设备，并记录每组独立身份数。

## 评测命令

```bash
SONAKIT_MINOR_AGE_THRESHOLD=15 uv run python scripts/evaluate_age.py labels.jsonl --split calibration > baseline.json
SONAKIT_MINOR_AGE_THRESHOLD=15 uv run python scripts/evaluate_age.py labels.jsonl --split holdout \
  --calibration-report baseline.json > holdout.json
```

默认检测范围为 `min_detection_score=0.4`、`min_face_area_ratio=0.015`、
`min_person_area_ratio=0.1`。`--policy` 可指定这三个检测范围字段；年龄边界只来自
服务配置，不接受旧的质量门槛或双年龄阈值。

先确定漏检、误报、检测召回、零评估比例及性能验收标准，再冻结检测策略。在独立测试集
验证已冻结策略；按验收数据调整策略后，应重新准备独立验收集。选定报告通过数据集及
评测契约摘要绑定，契约包括模型、检测范围、生效年龄界线、资源预算和指标定义。

## 指标口径

| 指标 | 定义 |
| --- | --- |
| `underage_false_pass` | 含已知低于生效年龄边界人物的图片中，成功返回 `has_suspected_minor=false` 的比例；包括零评估返回 |
| `adult_false_block` | 所有人均已知达到年龄边界的图片中，成功返回 `true` 的比例 |
| `adult_not_cleared` | 上述图片中返回 `true` 或发生请求错误的比例 |
| `request_failure` | 所有图片中的输入、资源、推理和超时错误比例 |
| `zero_evaluated_person` | 所有图片中成功返回但评估人数为零的比例，单独于请求错误统计 |
| `screening_completed` | 成功取得完整两态响应的比例，不等同于所有真实人物都被检出或评估 |
| 人脸检测召回 | 对全部检出的人物人脸框与可见标注框进行一对一匹配，IoU 至少 0.50；跳过估龄的人脸仍参与检测召回统计 |
| 人脸匹配后的估龄覆盖 | 已匹配人脸是否实际取得人物估龄，按短边尺寸和人物拍摄条件分组 |
| 跳过原因 | 汇总 `below_area_threshold` 和 `no_usable_crop` |

整图风险按全部真实人物标签计算，不因系统过滤小目标而缩减分母。纯人体估龄参与整图
判定，人脸召回不统计不存在的人脸框。报告同时包含定位误差、重复框、未匹配框、
处理延迟及身份连通分量的保守 95% 区间。没有实岁标签的素材只用于分布与功能回归，
不能宣称年龄准确率。
