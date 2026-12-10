# 年龄检测标注评测

本地评测复用生产解码、YOLO 人脸与人体检测、官方人物关联和 MiVOLO 双路估龄。脚本按方向校正后的原图坐标匹配人脸，并用标注中的全体人物判断整图是否包含未成年人。 [评测脚本](../scripts/evaluate_age.py) · [HTTP 与容器验证](image-age-validation.md)

## 准备标注

使用 UTF-8 JSON Lines 文件，每行描述一张图。示例中的身份和年龄为占位数据。

```json
{"image":"calibration/phone.heic","split":"calibration","people":[{"identity":"p001","age":17,"box":[96,120,54,62],"conditions":{"lighting":"dim","pose":"frontal","occlusion":"none","sharpness":"normal"}}],"groups":{"device":"ios","scene":"selfie","age_stratum":"16-17"}}
{"image":"holdout/group.jpg","split":"holdout","people":[{"identity":"p002","age":22,"box":[610,490,70,80]},{"identity":"p003","age":16,"box":null}],"groups":{"device":"android","scene":"group","lighting":"outdoor","age_stratum":"contains_16-17"}}
```

- `image` 相对标注文件目录解析。脚本对图片字节和标注生成数据集摘要，并拒绝重复图片。
- `people` 列出场景中的全部人物。使用跨照片稳定的匿名 `identity`，填写拍摄时实岁。未知年龄填 `null`。只在所有人年龄均已知且均成年时纳入成年人分母。只要有一个已知未成年的人，就纳入未成年人分母。
- `box` 为方向校正后的原图像素坐标 `[x,y,width,height]`。对无法标注人脸的已知人物填 `null` 并保留其身份和年龄。背脸、遮挡或画面边缘的人仍进入整图风险判断。
- `people[].conditions` 可记录同一图片中因人而异的条件。建议统一标注 `pose`、`occlusion`、`sharpness`、`lighting`、边缘或跨分块位置。可见脸参与检测召回分组。无法标注人脸的已知人物仍计入整图风险。
- `groups` 是自定义图片分组。采样覆盖自拍和多人图、13 至 17 岁和 18 至 25 岁、设备、光照、姿态、遮挡和压缩，重点检查阈值附近的独立身份数。自然合照应完整标注全部可见人脸，便于解释未匹配输出。
- 将人物及其共同出现的照片划到同一个数据分区。提供 `calibration` 和 `holdout` 两组。脚本会检查共享人物身份和完全相同的图像字节。划分时也需识别和隔离同一场景的连拍、转码和裁剪版本。

## 校准与独立验收

1. 预先确定整图未成年人误放率上限、成年人误拦和无法评估率上限，以及目标尺寸的人脸召回下限。业务 `inconclusive` 转入复核，HTTP 错误按原因重试或处理。成年界线为 18 岁，候选策略通过 `suspected_below` 和 `adult_from` 定义疑似阈值、成年阈值与中间灰区，重点覆盖实岁 16–17 和 18–20 的独立身份。
2. 在 `calibration` 上运行默认策略与预先选定的候选。候选 JSON 可设为 `{"min_face_side":32,"min_detection_score":0.4,"suspected_below":18,"adult_from":18}`，可评估候选过滤、最小人脸尺寸、清晰度和曝光门槛。眼鼻几何与倾斜角已从准入条件移除。初始基线未校准，两个估龄阈值均为 18。对灰区宽度的选择以真实年龄标签评估漏放、误报和无法判定率。 [AgePolicy 定义](../src/sonakit/capabilities/image_minor_detection/models.py)
3. 选定候选后，用 `--calibration-report` 绑定选定校准报告并运行 `holdout`。它检查数据集摘要和评测契约摘要，后者包含模型清单、运行策略版本、阈值、处理预算和指标定义。按预设标准一次验收，优先检查未成年人误放率的置信区间上界和分组样本量。若根据验收结果调整参数，另备身份独立的验收集。
4. 将校准报告、独立验收报告、验收标准和批准结果连同待发布代码版本归档。在目标部署上另跑 HTTP 和混合流量验收。启用自动放行需要真实年龄标签的业务验收和适用的权重授权。

```bash
uv run python scripts/evaluate_age.py labels.jsonl --split calibration > baseline.json
uv run python scripts/evaluate_age.py labels.jsonl --split calibration \
  --policy candidate.json > calibration.json
uv run python scripts/evaluate_age.py labels.jsonl --split holdout \
  --policy candidate.json --calibration-report calibration.json > holdout.json
```

## 报告口径

| 指标 | 计算方式 |
| --- | --- |
| 整图未成年人误放率 | 在所有含已知 18 岁以下人物的图片中，统计返回 `decision=no_minor_detected` 的比例。未被模型框匹配的人也进入分母 |
| 整图成年人误拦率 | 在所有人物均为已知成年人的图片中，统计返回 `decision=minor_suspected` 的比例。`adult_not_cleared` 同时计入无法评估的错误 |
| 无法评估率和分析完整率 | `unable_to_evaluate` 统计全部图片中的 `inconclusive` 和 HTTP 错误。`analysis_complete` 采用成功响应或错误诊断中的分析完成标记。输入、资源及处理错误按错误码列出 |
| 人脸召回和无法估龄率 | 对可见标注框和响应诊断中的框做一对一匹配，IoU 至少 0.50。按原图框短边和单人条件分别统计召回，已匹配框中缺少估龄值的比例单独报告 |
| 输出框质量 | 报告匹配框平均 IoU、中心点误差 P50 和 P95。未匹配且与任一标注达到匹配 IoU 的框计为重复，其余未匹配框另报 |

整图指标和召回率带分子、分母、独立身份连通分量数以及 95% 置信区间。按人物共现把关联照片聚成分量，用分量样本数加权的 Hoeffding 界报告保守区间。区间假设各分量可视为独立，相关的采集批次需要相应设计。分组区间单独计算，独立分量少时区间会宽。空分母显示为 `null`。

几何覆盖可用合成边角样本验收。检测输入长边缩放至 640，短边按步长 32 最小填充。大图中的小脸可能在缩放后漏检；应在标注合照上确认目标人脸尺寸的召回率和置信区间。仓库素材可以验证流程，真实年龄指标仍需带拍摄年龄标签的业务样本。 [NIST FATE AEV](https://pages.nist.gov/frvt/html/frvt_age_estimation.html)
