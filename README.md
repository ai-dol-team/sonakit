# SonaKit

SonaKit 是一个通用能力服务平台。项目采用 API First 和单点能力服务化设计，每个 capability 拥有独立的 HTTP 契约、参数模型、处理服务和运行时检查。

当前版本提供：

- 多语言动态文本图片水印
- JPEG、PNG、WebP 图片压缩
- JPEG、PNG、WebP 格式转换
- 本地裸露部位检测与指定区域黑色遮挡
- 本地多人脸年龄估计与未成年人风险三态检测
- 二维码生成与识别
- 远程视频 JPEG 封面抽帧

## 目录设计

```text
src/
└── sonakit/                 # 可安装、可导入的 Python 包
    ├── api/                 # API 聚合
    ├── capabilities/        # 相互独立的能力模块
    ├── core/                # 配置、错误、日志、能力注册
    ├── media/               # 安全图片解码和编码底座
    └── app.py               # FastAPI 应用入口
tests/                       # 服务和完整应用测试
```

`src/sonakit` 是标准 Python `src layout`。外层 `src` 隔离源码与项目根目录，内层 `sonakit` 提供稳定的包命名空间，避免开发环境因为当前目录在 `sys.path` 中而掩盖安装或镜像问题。

## 启动

生产交付物为 Docker 镜像，容器固定监听 `62793`：

```bash
docker build -t sonakit:local .
docker run --rm -p 62793:62793 sonakit:local
```

也可以使用 Compose：

```bash
docker compose up --build
```

启动后可访问：

- API 文档：`http://localhost:62793/docs`
- OpenAPI：`http://localhost:62793/openapi.json`
- 健康检查：`http://localhost:62793/api/v1/health`
- 能力列表：`http://localhost:62793/api/v1/capabilities`

## 通用图片约束

- 按文件实际内容识别格式，不信任扩展名或 `Content-Type`。
- 输入仅支持 JPEG、PNG 和静态 WebP。
- 上传文件最大 20 MiB，解码后最大 4000 万像素，单边最大 16384px。
- 自动应用 EXIF Orientation，保留视觉方向和尺寸，不裁剪、不缩放。
- ICC profile 转换到 sRGB；输出移除 EXIF、GPS、注释和其他输入元数据。
- PNG 和 WebP 在能力允许时保留透明通道；输出 JPEG 时使用指定背景色铺底。
- 每个 worker 默认最多同时处理 2 张图片，生产镜像默认启动 1 个 worker。

所有能力请求必须携带 UUID v4 格式的 `X-Request-ID`。服务仅使用该 ID 关联日志，`service_name` 由全局部署变量 `SERVICE_NAME`（默认 `sonakit`）提供，不从调用方请求头读取。失败响应包含 `code`、`detail` 和 `request_id`；调用 Sonakit 不需要 token，适用于受信任的内部服务调用。

## 图片水印

`POST /api/v1/image/watermark`，请求类型为 `multipart/form-data`，成功后直接返回源格式图片。

`text` 是每次请求动态传入的任意文本，不是固定文案，也没有文案白名单。客户端应根据当前界面语言传入已经本地化的文案；服务不翻译文本、不接收 `locale`，只根据实际 Unicode 书写系统选择字体。

| 字段 | 必填 | 默认值 | 规则 |
|---|---:|---|---|
| `file` | 是 | - | JPEG、PNG 或静态 WebP |
| `text` | 是 | - | NFC 规范化，去除首尾空白，1-128 字符，单行 |
| `layout` | 否 | `tiled` | `tiled` 铺满图片；`single` 单点水印 |
| `position` | 否 | `bottom_right` | 九宫格位置，仅用于 `single` |
| `font_size` | 否 | `16` | 8-512px；放不下时自动缩小 |
| `font_weight` | 否 | `600` | `400` Regular 或 `600` SemiBold/Bold |
| `letter_spacing` | 否 | `1.1` | Unicode 字素簇之间的额外像素间距，0-20 |
| `color` | 否 | `#FFFFFF` | `#RRGGBB` |
| `opacity` | 否 | `0.5` | 0.05-1.0 |
| `rotation_degrees` | 否 | `-28` | -180 至 180，正数按 CSS 约定顺时针 |
| `tile_width` | 否 | `150` | 平铺单元宽度，32-4096px |
| `tile_height` | 否 | `81` | 平铺单元高度，24-4096px |
| `margin` | 否 | 短边 3%，8-64px | 0-4096px，仅用于 `single` |
| `offset_x` | 否 | `0` | 单点位移或平铺相位，正数向右 |
| `offset_y` | 否 | `0` | 单点位移或平铺相位，正数向下 |
| `stroke_color` | 否 | `#000000` | `#RRGGBB` |
| `stroke_width` | 否 | `0` | 0-32px，0 表示无描边 |

默认 `tiled` 会按 `tile_width` 和 `tile_height` 生成交错平铺网格，覆盖整张图片并返回实际水印实例数。单次最多生成 10000 个实例，避免异常平铺参数造成不可控资源消耗。文字无法容纳时逐像素缩小到 8px；仍无法容纳会返回 `400`，不会修改或截断客户端传入的文案。

内置 Noto 字体覆盖拉丁、西里尔、简体中文、日文、天城文、泰卢固文和泰米尔文，可渲染以下 14 种目标语言对应的书写系统：English、中文、Čeština、Deutsch、Español、Français、Italiano、日本語、Polski、Português、Русский、हिन्दी、తెలుగు、தமிழ்。出现假名时使用日文字体，纯汉字使用简体中文字体；无法由单个内置字体完整覆盖的混合文本会明确拒绝。

```bash
curl -X POST http://localhost:62793/api/v1/image/watermark \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -F 'file=@source.png' \
  -F 'text=免费试用' \
  -F 'font_weight=600' \
  -F 'rotation_degrees=-28' \
  --output watermarked.png
```

响应头包含 `X-Image-Width`、`X-Image-Height`、`X-Watermark-Font-Size`、`X-Watermark-Layout` 和 `X-Watermark-Count`。`layout=single` 时还包含 `X-Watermark-Position`。

## 图片压缩

`POST /api/v1/image/compress`，请求类型为 `multipart/form-data`，保持源格式和尺寸。

| 字段 | 必填 | 默认值 | 规则 |
|---|---:|---|---|
| `file` | 是 | - | JPEG、PNG 或静态 WebP |
| `quality` | 否 | `80` | 1-100，作用于 JPEG/WebP |
| `optimize` | 否 | `true` | 启用编码器优化 |
| `progressive` | 否 | `true` | 仅作用于 JPEG |
| `png_colors` | 否 | - | 2-256；传入时对 PNG 做有损颜色量化 |

```bash
curl -X POST http://localhost:62793/api/v1/image/compress \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -F 'file=@source.webp' \
  -F 'quality=75' \
  --output compressed.webp
```

响应头包含源/输出格式、尺寸、`X-Source-Bytes`、`X-Output-Bytes` 和 `X-Compression-Ratio`。压缩结果不保证一定小于源文件，客户端应以响应头中的实际字节数判断。

## 图片格式转换

`POST /api/v1/image/convert`，请求类型为 `multipart/form-data`。

| 字段 | 必填 | 默认值 | 规则 |
|---|---:|---|---|
| `file` | 是 | - | JPEG、PNG 或静态 WebP |
| `target_format` | 是 | - | `jpeg`、`png`、`webp` |
| `quality` | 否 | `90` | 1-100，作用于 JPEG/WebP |
| `background_color` | 否 | `#FFFFFF` | 转 JPEG 时用于透明区域铺底 |

```bash
curl -X POST http://localhost:62793/api/v1/image/convert \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -F 'file=@source.png' \
  -F 'target_format=webp' \
  -F 'quality=88' \
  --output converted.webp
```

## 图片裸露部位检测与遮挡

两个接口均使用 `multipart/form-data` 上传图片，并复用通用图片格式、上传大小和解码尺寸约束。模型在本地运行，图片不会发送到第三方推理服务。

| 字段 | 必填 | 默认值 | 规则 |
|---|---:|---|---|
| `file` | 是 | - | JPEG、PNG 或静态 WebP |
| `min_score` | 否 | `0.5` | `0.25`-`1.0`，只保留达到阈值的检测结果 |
| `classes` | 否 | 依接口而定 | 可重复的类别字段，最多 18 项；支持值见下表 |

NudeNet 上游后处理带有固定的 `0.25` 分数过滤，因此 API 不接受更低阈值。`score` 是单个检测区域的模型置信度，不代表整张图片违规的概率。服务不输出整图“安全/不安全”结论；调用方应结合类别、阈值和业务场景制定审核规则。当前接口处理静态图片，不直接处理视频。

### 检测

`POST /api/v1/image/nudity/detect` 返回 JSON。未传 `classes` 时返回所有类别中达到阈值的结果；传入时只保留指定类别。

```bash
curl --fail-with-body -X POST http://localhost:62793/api/v1/image/nudity/detect \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -F 'file=@source.png' \
  -F 'min_score=0.6' \
  -F 'classes=FEMALE_BREAST_EXPOSED' \
  -F 'classes=MALE_GENITALIA_EXPOSED'
```

响应结构示例：

```json
{
  "width": 640,
  "height": 360,
  "count": 1,
  "model": "640m",
  "detections": [
    {
      "class": "FEMALE_BREAST_EXPOSED",
      "score": 0.83,
      "box": [120, 70, 60, 55]
    }
  ]
}
```

`box` 为 `[x, y, width, height]`，单位为像素，原点在左上角。坐标和响应尺寸以应用 EXIF 方向修正后的图片为准，检测框裁剪到图片边界。没有符合条件的结果时仍返回 `200`，`count` 为 `0`，`detections` 为 `[]`；这不保证图片没有敏感内容。

### 遮挡

`POST /api/v1/image/nudity/censor` 将符合条件的检测框填充为黑色，直接返回与输入相同格式、相同视觉尺寸的图片。未传 `classes` 时，仅遮挡以下五个裸露类别：

- `FEMALE_GENITALIA_EXPOSED`
- `MALE_GENITALIA_EXPOSED`
- `FEMALE_BREAST_EXPOSED`
- `BUTTOCKS_EXPOSED`
- `ANUS_EXPOSED`

传入 `classes` 会替换默认列表，例如仅遮挡指定的两类：

```bash
curl --fail-with-body -X POST http://localhost:62793/api/v1/image/nudity/censor \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -F 'file=@source.png' \
  -F 'min_score=0.5' \
  -F 'classes=FEMALE_BREAST_EXPOSED' \
  -F 'classes=MALE_GENITALIA_EXPOSED' \
  --output censored.png
```

响应头包含 `X-Image-Width`、`X-Image-Height` 和 `X-Censored-Count`（实际遮挡框数量）。PNG/WebP 保留遮挡区域外的透明度，遮挡区域填充为不透明黑色。所有输出均重新编码并移除输入元数据；JPEG/WebP 的重新编码可能改变遮挡区域外的像素。未检测到符合条件的区域时返回 `200` 和 `X-Censored-Count: 0`，仍执行规范化与重新编码，不保证与输入文件逐字节相同。

支持的 18 个类别：

| 部位 | 类别 |
|---|---|
| 生殖器 | `FEMALE_GENITALIA_COVERED`、`FEMALE_GENITALIA_EXPOSED`、`MALE_GENITALIA_EXPOSED` |
| 胸部 | `FEMALE_BREAST_COVERED`、`FEMALE_BREAST_EXPOSED`、`MALE_BREAST_EXPOSED` |
| 臀部 | `BUTTOCKS_COVERED`、`BUTTOCKS_EXPOSED` |
| 肛门 | `ANUS_COVERED`、`ANUS_EXPOSED` |
| 腹部 | `BELLY_COVERED`、`BELLY_EXPOSED` |
| 腋下 | `ARMPITS_COVERED`、`ARMPITS_EXPOSED` |
| 脚部 | `FEET_COVERED`、`FEET_EXPOSED` |
| 人脸 | `FACE_FEMALE`、`FACE_MALE` |

### 模型与部署

固定依赖 `nudenet==3.4.2`，默认使用 `640m` ONNX 模型，以 `640×640` 输入进行 CPU 推理。`640m` 权重来自上游[官方模型发布](https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx)，由 `scripts/download_nudity_model.py` 在构建或本地准备阶段下载并校验，再随应用构建包打包。Docker 的独立 `models` 构建阶段自动调用该脚本，校验固定的文件大小与 SHA-256，再将权重复制进应用安装包。默认镜像已包含 `640m`，无需配置 volume 或绑定挂载；每次启动、重启容器都直接读取镜像内的模型，不会重复下载。模型构建层可复用 Docker 缓存，单独修改应用代码不会使未变更的模型层失效；清空缓存或使用 `--no-cache` 重新构建时仍需下载。NudeNet 依赖自带的 `320n` 不是本服务默认使用的模型。

每个 worker 启动时加载并预热一次，加载或预热失败会阻止服务启动。模型检测在工作线程中执行，并受专用并发上限及通用图片并发上限控制；增加 Gunicorn worker 数量会分别增加模型副本和并发额度。`640m` 的模型规模和输入分辨率更大，实际延迟、内存及吞吐需要在部署机器上测试。

本地启动前，先安装依赖并准备默认权重：

```bash
uv sync --python 3.11 --all-groups
uv run python scripts/download_nudity_model.py
```

脚本下载到源码中的模型资源目录；本地 editable 安装可直接使用该文件。再次运行脚本时，已有模型通过大小与 SHA-256 校验后直接复用。模型文件不提交 Git，也不进入本地 Docker 构建上下文；镜像使用独立模型阶段生成的权重。模型未准备完成时不会在启动或请求阶段自动下载，而是启动失败。

需要替换默认权重时，可通过 `SONAKIT_NUDITY_MODEL_PATH` 指向自行准备的模型，并让 `SONAKIT_NUDITY_INFERENCE_RESOLUTION` 与权重匹配（`640` 或 `320`）。例如挂载其他 640 模型：

```bash
docker run --rm -p 62793:62793 \
  --mount type=bind,src=/absolute/path/to/640m.onnx,dst=/models/640m.onnx,readonly \
  -e SONAKIT_NUDITY_MODEL_PATH=/models/640m.onnx \
  -e SONAKIT_NUDITY_INFERENCE_RESOLUTION=640 \
  sonakit:local
```

`SONAKIT_NUDITY_QUEUE_TIMEOUT_SECONDS` 只限制等待处理名额的时间，不中止已经开始的模型推理。等待超时返回 `503 / nudity_busy`；运行时不可用返回 `503 / nudity_unavailable`；推理异常返回 `503 / nudity_inference_failed`，不会伪装成空检测结果。

上游仓库的 [`LICENSE`](https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE) 和 `LICENSE.md` 为 AGPL-3.0 文本，但 [`setup.py`](https://github.com/notAI-tech/NudeNet/blob/v3/setup.py) 标注 MIT。对外提供服务或分发镜像前，需要确认上游代码与模型权重的适用许可；不能仅根据包元数据认定其为 MIT。

## 图片年龄检测

`POST /api/v1/image/age/detect`，使用 `multipart/form-data` 上传 `file`，返回 JSON。
固定使用 **YuNet + 官方 MiVOLO v2**，CPU FP32、本地离线、人脸输入模式。
按文件实际内容识别 **JPEG、PNG、静态 WebP、静态 HEIC/HEIF**，可直接上传手机相册原图。
HEIC/HEIF 支持本镜像的 libheif/HEVC 解码器能打开的单张主图。其它图片接口的输入和输出格式见各自契约。

```bash
curl --fail-with-body -X POST http://localhost:62793/api/v1/image/age/detect \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -F 'file=@source.HEIC'
```

| 输入场景 | 接口行为 |
| --- | --- |
| HEIC 人像或带 HDR 增益图的照片 | 使用主图，跳过独立辅助图、深度图和缩略图。主图内的透明通道与白底合成 |
| Live Photo | 上传导出的关键静态照片。配对 MOV 返回 `415` |
| 动画、HEIF 序列或有多张独立照片的 HEIF | 返回 `400 / invalid_image`，请导出其中一张静态照片 |
| ProRAW/DNG 或不支持的 HEIF 编码 | 返回 `415 / unsupported_image_format`，请导出 JPEG |
| 损坏图像 | 返回 `400 / invalid_image`，请重新导出文件 |
| 默认超过 20 MiB、40 MP 或单边 16,384 px | 返回 `413 / image_too_large`，请缩小分辨率或文件大小后上传。48 MP 原图适用此限制 |

图片会规范化为模型使用的 8 位 sRGB。HEIF 采用容器的旋转与镜像变换，JPEG 等格式
采用 EXIF 方向。嵌入的 ICC 经 LittleCMS 转换。受支持的 NCLX 色域和传递曲线转换到
sRGB，PQ/HLG 主图使用固定 SDR 参考白与高光压缩。带 Apple HDR 增益图的照片直接使用其
主图。HEIF 解码器固定为 `pillow-heif 1.9.0 / libheif 1.23.7`，单线程离线解码。

响应示例（数值为说明用途）：

```json
{
  "width": 640,
  "height": 480,
  "status": "unknown",
  "age_threshold": 18,
  "face_count": 1,
  "analysis_complete": true,
  "coverage": "detected_faces_only",
  "inference_mode": "face_only",
  "reasons": [],
  "faces": [
    {
      "box": [120, 80, 100, 130],
      "detection_score": 0.94,
      "status": "unknown",
      "reasons": ["age_uncertain"],
      "estimated_age": 19.6
    }
  ],
  "model_version": "yunet-2023mar+mivolo-v2-e8bdd8a-face-only-fp32",
  "policy_version": "mivolo-v2-face-only-heuristic-v1-minor16-adult25-quality64",
  "policy_calibrated": false
}
```

### 结果与决策边界

| `status` | 含义 |
|---|---|
| `minor_suspected` | 至少一张合格人脸的估计年龄低于 16 |
| `no_minor_detected` | 已检出人脸均满足成年策略，且预定分析步骤完成 |
| `unknown` | 无人脸、年龄临界、质量不足，或存在已知分析缺口 |

任何一张合格人脸疑似未成年，整图优先返回 `minor_suspected`，即使还有未知人脸或分析不完整；
否则有未知人脸或处理不完整即为 `unknown`。没有检测到人脸也是 `unknown`。
`face_count` 是本次返回的人脸数，达到上限时不代表整图总人数。
`analysis_complete` 仅说明预定步骤完成，不保证找到了所有人物。

`box` 为方向修正后原图的 `[x,y,width,height]` 像素坐标。
`detection_score` 只表示人脸检测分数。MiVOLO v2 输出单个回归年龄，
`estimated_age` 不等于真实年龄，不提供年龄置信区间或已校准的未成年概率。
质量不合格或未推理的人脸返回 `estimated_age=null`。

固定启发式策略：估计年龄 `<16` 标记疑似未成年，`16 <= age <25` 进入灰区，
`age >=25` 满足成年规则。这些门槛未经业务年龄数据校准，不能据此承诺漏放率。
响应明确标记 `policy_calibrated=false`；自动放行前应使用有可靠年龄标签的独立业务样本
校准并验收完整链路。修改策略时必须更新 `policy_version` 和回归测试。

### 检测、质量与官方预处理

- YuNet 2023mar 检测阈值 0.6，进入年龄推理的人脸分数至少为 0.8。
  1024px 概览加确定性重叠分块，跨分块 NMS 去重后逐脸分析。默认 20 块覆盖
  4000×3000 和 4032×3024 原图的全部空间，竖图亦同。超出原始尺度预算时，
  先缩放各分块以保留全图空间覆盖，并标记 `detection_budget_exceeded`。
- 质量门控：原图人脸短边至少 64px、双眼距离至少 20px、边界截断检查、
  眼鼻关键点几何一致性检查（姿态代理指标）、64px 归一化图上的拉普拉斯清晰度和曝光检查。
  不合格人脸返回 `unknown`，跳过年龄推理。
- 官方 v2 使用矩形人脸裁剪，**不做人脸关键点对齐**。将原图裁剪转换成 BGR 传给
  官方处理器，由其按比例缩放并黑色补边到 384×384，再执行 BGR→RGB、除以 255、
  ImageNet mean `[0.485,0.456,0.406]` / std `[0.229,0.224,0.225]` 归一化及 NCHW FP32。
- v2 权重是双路网络。人脸模式使用官方处理器的 `images=[None]` 缺失人体模态路径，
  与官方 `use_persons=False` 的处理语义相同；没有人体裁剪或人体辅助推理，
  不使用整图或人脸冒充人体。若以后启用人体辅助，需要真实人体检测和人脸—人体匹配。
- 分块、总候选、人脸数量或时间预算用尽会设置 `analysis_complete=false` 和对应原因；
  已知未分析部分不得触发成年放行。已经发现的疑似未成年结果仍保留。

**覆盖缺口：**仅覆盖检出的人脸，没有人体覆盖检查、专用遮挡识别或活体检测。
几何和清晰度等检查不能可靠识别全部口罩、遮挡、滤镜、屏摄或合成脸。
关键点几何不是可靠的真实头姿估计，部分明显旋转仍可能未被识别；
漏脸、背影、严重侧脸、小脸和分布外输入可能无法发现。
`no_minor_detected` 不保证整图没有未成年人；年龄检测不验证身份。

### 固定依赖、离线准备与部署

使用 Python 3.11（依赖支持范围 3.11–3.12），核心版本按官方要求固定：
`torch==2.5.1`、`torchvision==0.20.1`、`timm==0.8.13.dev0`、
`transformers==4.51.0`、`accelerate==1.8.1`；全部依赖记录于 `uv.lock`。
Linux 使用 PyTorch 官方 CPU wheel 索引，避免默认安装 CUDA 运行库。

官方推理所需源文件按固定 revision 原样保存在 `vendor/mivolo-runtime`，
通过独立的本地源码包正常安装。包元数据由本项目维护，上游实现文件不修改。
不安装无关的 YOLO 检测/跟踪依赖；运行时无 monkey patch、第三方包修改、伪造模块或模型回退。
HF 模型类通过静态 import 使用，不调用 `AutoModel` 或 `trust_remote_code=True`。
模型配置、处理器配置、Safetensors 权重与源码均校验固定 SHA-256；权重加载时强制
`local_files_only=True`、`use_safetensors=True`，任何缺失/多余/不匹配的参数都会使启动失败。

```bash
uv sync --python 3.11 --frozen --all-groups
uv run python scripts/download_nudity_model.py
uv run python scripts/download_age_models.py
uv run uvicorn sonakit.app:app --host 0.0.0.0 --port 62793
```

MiVOLO v2 权重 revision 为 `e8bdd8aec21ae468cbfe73b41f52550105ad8fbf`，
MiVOLO 代码 revision 为 `37475e3f8818b5f22448003feec3e64b01bfb188`。
年龄检测权重和配置约 115.3 MB，在准备/构建阶段下载，校验完成后原子替换。
模型二进制不提交 Git，Docker 模型阶段会准备并打包；重启容器不需要联网。
代码在 Git 中固定，准备阶段和运行时均验证其完整性。

```bash
docker build -t sonakit:local .
docker run --rm -p 62793:62793 sonakit:local
```

Docker 镜像设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 和禁用 HF telemetry。
所有人脸检测、质量检查和年龄估计在本地执行，不把图片发送到第三方或云端 API。
年龄接口使用独立的上传名额，通过公开 multipart 解析器 API 在内存流式解析，
不使用默认 UploadFile 临时文件。只允许一个 `file` 字段，文件最多 20 MiB，额外 multipart
开销最多 64 KiB，单个 part 的原始头部最多 8 KiB。上传默认 30 秒超时，返回
`408 / age_upload_timeout` 并释放名额；推理过程中不把图片、裁剪或年龄写入应用日志或持久化文件。
如需挂载同一组固定权重，可设置 `SONAKIT_AGE_MODEL_DIR=/models/age`；目录内仍必须通过
相同清单校验。每个 worker 加载一套模型并预热。

上传结束后，服务先探测主图与方向修正后的尺寸，再进入推理调度器。等待中的图片默认最多
8 张且合计不超过 40 MiB。年龄检测使用自己的推理调度器，从容器的可用内存中按像素数
为每张图预留解码空间，取得名额后执行一次像素解码。
容器已用内存包含常驻模型。调度器另外保留 128 MiB 余量，并为每张在途图预留压缩数据、
128 MiB 工作空间和像素缓冲。普通图按每像素 24 字节估算，带透明通道或高位深的图按
32 字节。Linux cgroup 实测结果用于评估这些预算。

默认从 1 个推理名额启动。单 worker 的 Linux 部署在能读取 cgroup v2 资源指标时，
如有持续排队且 CPU、内存和处理耗时允许，可自动升至 2 个名额。
资源或延迟出现压力时降回 1，已开始的任务继续执行。资源指标不可读，或
`GUNICORN_WORKERS` / `WEB_CONCURRENCY` 声明了多个 worker 时，自动模式保持每 worker
1 个名额，并按声明的 worker 数量平分 cgroup 可用内存。自定义启动命令应声明实际
worker 数，也可使用每容器一个 worker。可设置 `SONAKIT_AGE_CONCURRENCY` 固定每
worker 的推理名额。

上传名额已满、队列已满或等待超时、解码内存预算不足时返回 `503 / age_busy`。
运行时不可用返回 `503 / age_unavailable`；
推理异常或无效输出返回 `503 / age_inference_failed`。故障不返回成功的空检测。
`SONAKIT_AGE_PROCESSING_TIMEOUT_SECONDS` 覆盖解码、人脸检测、质量检查和估龄。
每阶段及原生调用返回时检查时间，预算用尽附带 `processing_budget_exceeded` 和
`analysis_complete=false`，即使没有检出人脸也一样。正在执行的原生工作完成后释放名额。

### 许可与验证范围

公开手机样本、分块覆盖和混合负载数据见 [本地验证记录](docs/image-age-validation.md)。
实岁标签、身份隔离、质量门槛校准和独立验收见 [标注评测流程](docs/age-evaluation.md)。

YuNet 为 MIT；MiVOLO 仓库代码为 Apache-2.0；官方 HF v2 仓库/权重标注
**CC-BY-NC-4.0**，商用需另获授权。当前开发选型不代表已获得商业授权，也未进行付费采购。
保留作者归属和许可证，详见
[`image_age/assets/README.md`](src/sonakit/capabilities/image_age/assets/README.md) 与
[`vendor/mivolo-runtime/README.md`](vendor/mivolo-runtime/README.md)。

`uv run pytest tests/test_image_age.py tests/test_age_model_download.py` 包括契约/逻辑测试、
官方预处理数值验证、源码完整性与下载校验，以及真实模型的断网冒烟测试。
未准备真实权重时，真实模型测试会明确跳过；发布前必须准备并确认该测试实际执行。
NASA 公共领域示例仅验证检测和真实模型链路，不验证真实年龄或未成年人准确率。

完整 Docker 黑盒测试使用镜像内的真实模型与生产 Gunicorn 启动方式，容器禁用外网、
根文件系统只读，仅 `/tmp` 使用内存文件系统；测试脚本与示例图只读挂载。

```bash
docker build -t sonakit:mivolo-v2 .
docker run --rm --network none --read-only \
  --tmpfs /tmp:rw,nosuid,noexec,size=128m \
  --mount type=bind,src="$(pwd)/scripts/test_age_docker.py",dst=/test_age_docker.py,readonly \
  --mount type=bind,src="$(pwd)/tests/fixtures/age/astronaut.png",dst=/astronaut.png,readonly \
  sonakit:mivolo-v2 python /test_age_docker.py --fixture /astronaut.png
docker run --rm --network none --read-only \
  --tmpfs /tmp:rw,nosuid,noexec,size=128m \
  --mount type=bind,src="$(pwd)/scripts/test_docker_regression.py",dst=/test_docker_regression.py,readonly \
  sonakit:mivolo-v2 python /test_docker_regression.py --start-server
```

尚未完成业务年龄数据集评测，未验证未成年人整图漏放率、成年人误拦截率、不同人群偏差和
生产机器上的 P95 延迟。上线前应按身份划分独立测试集，重点评估 13–17 岁、18–25 岁、
多人图、小脸和不同拍摄条件，并连同 `unknown` 比例、覆盖率和置信区间报告结果。

## 二维码生成

`POST /api/v1/qrcode/generate`，请求类型为 `application/json`，返回 PNG。

```json
{
  "text": "https://example.com/order/4W9X2",
  "error_correction": "M",
  "box_size": 10,
  "border": 4,
  "dark_color": "#000000",
  "light_color": "#FFFFFF"
}
```

`text` 长度为 1-2048 字符；纠错级别支持 `L`、`M`、`Q`、`H`；`box_size` 为 1-20；`border` 为 0-20。

## 二维码识别

`POST /api/v1/qrcode/recognize`，使用 `multipart/form-data` 上传 `file`。服务优先执行多二维码识别，并在需要时回退到单二维码识别。

```json
{
  "count": 1,
  "codes": [
    {
      "text": "https://example.com/order/4W9X2",
      "points": [[40.0, 40.0], [280.0, 40.0], [280.0, 280.0], [40.0, 280.0]]
    }
  ]
}
```

图片中没有可读取二维码时返回 `400` 和 `qr_code_not_found`。

## 视频封面抽帧

`POST /api/v1/video/thumbnail`，请求类型为 `application/json`。服务端通过 `ffprobe`
探测远程 HTTP(S) 视频时长，再通过 `ffmpeg` 流式输出单个 JPEG 帧；不会将完整视频下载到
Python 内存。

| 字段 | 必填 | 默认值 | 规则 |
|---|---:|---|---|
| `video_url` | 是 | - | 服务端可访问的 HTTP(S) 视频 URL |
| `prefer_first_frame` | 否 | `true` | 优先尝试 0.1、0.3、0.5 秒处的帧 |
| `fallback_random_window_seconds` | 否 | `3.0` | 0.1-3.0 秒的早期随机兜底窗口 |
| `max_output_width` | 否 | `1080` | 320-1080px，保持原始比例 |
| `frame_selection_strategy` | 否 | `near_start` | `near_start` 或 `random_cover` |
| `random_min_ratio` | 否 | `0.15` | `random_cover` 的最小时间比例，0-0.95 |
| `random_max_ratio` | 否 | `0.85` | `random_cover` 的最大时间比例，0-0.98，且不得小于最小值 |
| `random_candidate_count` | 否 | `3` | `random_cover` 的分段候选数，1-5 |

```bash
curl -X POST http://localhost:62793/api/v1/video/thumbnail \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -H 'Content-Type: application/json' \
  -d '{"video_url":"https://cdn.example.com/video.mp4","frame_selection_strategy":"random_cover"}' \
  --output preview.jpg
```

成功时响应为 `image/jpeg`，并带有 `X-Frame-Time-Seconds`、`X-Frame-Strategy` 和
`X-Source-Duration-Seconds`。缺少 `ffprobe` 或 `ffmpeg` 时服务会在启动阶段失败；远端视频
不可用或无法处理时返回 `502`，排队、探测和抽帧共享 60 秒处理截止时间，超时返回 `504`。

## 错误状态

| 状态码 | 含义 |
|---:|---|
| `400` | 图片损坏、动画图片、文本/布局失败、无可识别二维码等业务校验失败 |
| `413` | 上传大小、解码像素或图片边长超限 |
| `415` | 图片实际格式不支持 |
| `422` | 表单或 JSON 参数类型、范围、枚举不合法 |
| `502` | 远端视频无法探测、读取或解码 |
| `503` | 必需的运行时能力不可用、裸露检测处理名额等待超时或推理失败 |
| `504` | 远端视频处理超时 |

## 配置

环境变量统一使用 `SONAKIT_` 前缀：

| 环境变量 | 默认值 |
|---|---:|
| `SONAKIT_PORT` | `62793` |
| `SONAKIT_LOG_LEVEL` | `INFO` |
| `SONAKIT_MAX_UPLOAD_BYTES` | `20971520` |
| `SONAKIT_MAX_IMAGE_PIXELS` | `40000000` |
| `SONAKIT_MAX_IMAGE_DIMENSION` | `16384` |
| `SONAKIT_IMAGE_CONCURRENCY` | `2` |
| `SONAKIT_NUDITY_CONCURRENCY` | `1`，范围 `1`-`8` |
| `SONAKIT_NUDITY_QUEUE_TIMEOUT_SECONDS` | `5`，范围 `0.1`-`60`，仅等待处理名额 |
| `SONAKIT_NUDITY_MODEL_PATH` | 未设置，使用应用包内 `640m` 模型 |
| `SONAKIT_NUDITY_INFERENCE_RESOLUTION` | `640`；自定义模型可选 `320`，须与权重匹配 |
| `SONAKIT_AGE_MODEL_DIR` | 未设置，使用包内固定模型；指定目录仍校验相同清单 |
| `SONAKIT_AGE_CONCURRENCY` | 未设置时自动在 `1`–`2` 调度。显式设置 `1`–`8` 可固定每个 worker 的额度 |
| `SONAKIT_AGE_UPLOAD_CONCURRENCY` | `4`，独立上传名额，范围 `1`–`32` |
| `SONAKIT_AGE_QUEUE_MAX_REQUESTS` | `8`，推理队列等待请求数上限 |
| `SONAKIT_AGE_QUEUE_MAX_BYTES` | `41943040`，推理队列中上传文件的总字节数上限 |
| `SONAKIT_AGE_QUEUE_TIMEOUT_SECONDS` | `5`，范围 `0.1`–`60` |
| `SONAKIT_AGE_UPLOAD_TIMEOUT_SECONDS` | `30`，范围 `0.1`–`120`，超时返回 408 |
| `SONAKIT_AGE_PROCESSING_TIMEOUT_SECONDS` | `15`，范围 `0.1`–`120`，协作式推理预算 |
| `SONAKIT_AGE_MAX_FACES` | `32`，范围 `1`–`128`，超限进入不完整分析 |
| `SONAKIT_AGE_MAX_TILES` | `20`，范围 `1`–`64`，不含一张概览图 |
| `SONAKIT_VIDEO_THUMBNAIL_CONCURRENCY` | `2` |
| `SONAKIT_VIDEO_THUMBNAIL_MAX_DURATION_SECONDS` | `1800` |
| `SONAKIT_VIDEO_THUMBNAIL_MAX_OUTPUT_WIDTH` | `1080` |
| `SONAKIT_VIDEO_THUMBNAIL_TOTAL_TIMEOUT_SECONDS` | `60` |
| `SONAKIT_CORS_ORIGINS` | `[]`，JSON 数组 |

## 本地开发

项目要求 Python 3.11。macOS 上本地运行多语言水印测试时，Pillow 必须从源码链接 Homebrew RAQM：

```bash
brew install libraqm pkg-config
uv sync --python 3.11 --all-groups
LDFLAGS='-L/opt/homebrew/opt/libraqm/lib' \
CPPFLAGS='-I/opt/homebrew/opt/libraqm/include' \
PKG_CONFIG_PATH='/opt/homebrew/opt/libraqm/lib/pkgconfig:/opt/homebrew/lib/pkgconfig' \
uv pip install --reinstall --no-binary pillow pillow==12.3.0
uv run python scripts/download_nudity_model.py
uv run ruff check .
uv run pytest
```

生产镜像在构建阶段强制从源码编译 Pillow 并链接 RAQM，启动时还会验证 RAQM、全部 Regular/SemiBold/Bold 内置字体和字体 Unicode cmap；依赖缺失时直接启动失败。

字体来源及固定版本、哈希和 OFL 许可证见 `src/sonakit/capabilities/image_watermark/assets/fonts/README.md`。
