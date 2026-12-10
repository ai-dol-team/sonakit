# 年龄检测标注评测

本地评测复用生产解码、分块、YuNet、人脸质量门槛和 MiVOLO 估龄。脚本按方向校正后的原图坐标匹配人脸，并用标注中的全体人物判断整图是否包含未成年人。 [评测脚本](../scripts/evaluate_age.py) · [HTTP 与容器验证](image-age-validation.md)

## 准备标注

使用 UTF-8 JSON Lines 文件，每行描述一张图。示例中的身份和年龄为占位数据。

```json
{"image":"calibration/phone.heic","split":"calibration","people":[{"identity":"p001","age":17,"box":[96,120,54,62]}],"groups":{"device":"ios","scene":"selfie","lighting":"indoor","age_stratum":"16-17"}}
{"image":"holdout/group.jpg","split":"holdout","people":[{"identity":"p002","age":22,"box":[610,490,70,80]},{"identity":"p003","age":16,"box":null}],"groups":{"device":"android","scene":"group","lighting":"outdoor","age_stratum":"contains_16-17"}}
```

- `image` 相对标注文件目录解析。脚本对图片字节和标注生成数据集摘要，并拒绝重复图片。
- `people` 列出场景中的全部人物。使用跨照片稳定的匿名 `identity`，填写拍摄时实岁。未知年龄填 `null`。只在所有人年龄均已知且均成年时纳入成年人分母。只要有一个已知未成年的人，就纳入未成年人分母。
- `box` 为方向校正后的原图像素坐标 `[x,y,width,height]`。对无法标注人脸的已知人物填 `null` 并保留其身份和年龄。背脸、遮挡或画面边缘的人仍进入整图风险判断。
- `groups` 是自定义图片分组。采样覆盖自拍和多人图、13 至 17 岁和 18 至 25 岁、设备、光照、姿态、遮挡和压缩，重点检查阈值附近的独立身份数。自然合照应完整标注全部可见人脸，便于解释未匹配输出。
- 将人物及其共同出现的照片划到同一个数据分区。提供 `calibration` 和 `holdout` 两组。脚本会检查共享人物身份和完全相同的图像字节。划分时也需识别和隔离同一场景的连拍、转码和裁剪版本。

## 校准与独立验收

1. 预先确定整图未成年人误放率上限、成年人误拦与未知率上限，以及目标尺寸的人脸召回下限。明确 `unknown` 在实际业务中的动作。
2. 在 `calibration` 上运行默认策略与预先选定的候选。候选 JSON 可设为 `{"min_face_side":64,"min_eye_distance":20,"minor_below":16,"adult_from":25}`，也可调整检测分数、眼鼻几何代理、清晰度与曝光门槛。记录各门槛导致的质量原因和整图未知率。当前几何代理覆盖眼鼻关系和画面截断，专用遮挡及真实头部姿态仍需验证。 [AgePolicy 定义](../src/sonakit/capabilities/image_minor_screening/models.py)
3. 选定候选后记录输出的 `policy_sha256`、`dataset_sha256`、模型版本和处理预算。在 `holdout` 上按预设标准一次验收，优先检查未成年人误放率的置信区间上界和分组样本量。若根据验收结果调整参数，另备身份独立的验收集。
4. 使用离线报告评估候选。在目标部署上另跑 HTTP 和混合流量验收，再发布通过验收的策略版本。

```bash
uv run python scripts/evaluate_age.py labels.jsonl --split calibration > baseline.json
uv run python scripts/evaluate_age.py labels.jsonl --split calibration \
  --policy candidate.json > calibration.json
POLICY_SHA=$(python -c 'import json; print(json.load(open("calibration.json"))["policy_sha256"])')
uv run python scripts/evaluate_age.py labels.jsonl --split holdout \
  --policy candidate.json --expect-policy-sha256 "$POLICY_SHA" > holdout.json
```

## 报告口径

| 指标 | 计算方式 |
| --- | --- |
| 整图未成年人误放率 | 在所有含已知 18 岁以下人物的图片中，统计输出 `no_minor_detected` 的比例。未被模型框匹配的人也进入分母 |
| 整图成年人误拦率 | 在所有人物均为已知成年人的图片中，统计输出 `minor_suspected` 的比例。若业务也拦截 `unknown`，使用 `adult_not_cleared` |
| 未知率与完整率 | 使用全部图片，包括有输入或处理错误的图片。错误按未知计入并单独列出 |
| 小脸召回 | 对可见人脸框做一对一匹配，IoU 至少 0.50，按原图框短边分为 `<32`、`32–47`、`48–63`、`64–95` 和 `≥96` 像素 |
| 输出框质量 | 报告匹配框平均 IoU、中心点误差 P50 和 P95。未匹配且与任一标注达到匹配 IoU 的框计为重复，其余未匹配框另报 |

整图指标和召回率带分子、分母、独立身份连通分量数以及 95% 置信区间。按人物共现把关联照片聚成分量，用分量样本数加权的 Hoeffding 界报告保守区间。区间假设各分量可视为独立，相关的采集批次需要相应设计。分组区间单独计算，独立分量少时区间会宽。空分母显示为 `null`。

几何覆盖可用合成边角和跨分块样本验收。选定最低可检出尺寸和工作尺度时，应在标注合照上确认该尺寸的召回率和置信区间。仓库素材可以验证流程，真实年龄指标仍需带拍摄年龄标签的业务样本。 [SAHI](https://arxiv.org/abs/2202.06934) · [NIST FATE AEV](https://pages.nist.gov/frvt/html/frvt_age_estimation.html)
