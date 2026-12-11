# SonaKit

SonaKit 是一个通用能力服务平台。项目采用 API First 和单点能力服务化设计，每个 capability 拥有独立的 HTTP 契约、参数模型、处理服务和运行时检查。

当前版本提供：

- 多语言动态文本图片水印
- JPEG、PNG、WebP 图片压缩
- JPEG、PNG、WebP 格式转换
- 本地裸露部位检测与指定区域黑色遮挡
- 图片人物年龄估计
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

需要替换默认权重时，可通过 `SONAKIT_NUDITY_MODEL_PATH` 指向自行准备的模型，自定义权重使用与当前策略匹配的 640 px 输入。例如挂载其他 640 模型：

```bash
docker run --rm -p 62793:62793 \
  --mount type=bind,src=/absolute/path/to/640m.onnx,dst=/models/640m.onnx,readonly \
  -e SONAKIT_NUDITY_MODEL_PATH=/models/640m.onnx \
  sonakit:local
```


上游仓库的 [`LICENSE`](https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE) 和 `LICENSE.md` 为 AGPL-3.0 文本，但 [`setup.py`](https://github.com/notAI-tech/NudeNet/blob/v3/setup.py) 标注 MIT。对外提供服务或分发镜像前，需要确认上游代码与模型权重的适用许可；不能仅根据包元数据认定其为 MIT。

## 图片人物年龄估计

`POST /api/v1/image/age/estimate` 返回图片中各人物的位置和估计年龄。
能力标识为 `image_age_estimation`，OpenAPI 操作为 `estimate_image_ages`。

| Content-Type | 请求体 |
| --- | --- |
| `multipart/form-data` | 一个名为 `file` 的二进制部件 |
| `application/octet-stream` 或支持的图片媒体类型 | 图片原始字节 |
| `application/json` | `{"source":{"type":"base64","data":"..."}}` |
| `application/json` | `{"source":{"type":"url","url":"https://example.org/photo.jpg"}}` |

支持静态 JPEG、PNG、WebP 和支持的 HEIC/HEIF 主图，按文件内容识别格式。
默认图片上限为 20 MiB、4000 万像素、单边 16384px。URL 使用直连公网 HTTPS 443，
要求有效证书，拒绝重定向、私网地址、带凭证 URL 及 HTTP 内容编码。

成功返回 HTTP 200，响应只有 `people`，每个人物只有以下两个字段。

```json
{
  "people": [
    {
      "bounding_box": [0.12, 0.08, 0.30, 0.80],
      "estimated_age_years": 29.6
    },
    {
      "bounding_box": [0.62, 0.15, 0.20, 0.63],
      "estimated_age_years": null
    }
  ]
}
```

`bounding_box` 为方向校正后图片的归一化 `[x, y, width, height]`，范围为 0–1。
关联到同一人物的人脸和人体只返回一条结果，使用人体范围；只有人脸时使用人脸范围。
`estimated_age_years` 以岁为单位，返回估计年龄的原始小数值。
人物已检出但无法估龄时为 `null`；未检出人物时返回 `{"people":[]}`。
数组中的顺序仅用于本次结果展示。

请求示例（所有媒体请求要求有效的 `X-Request-ID`）：

```bash
curl -X POST http://localhost:62793/api/v1/image/age/estimate \
  -H 'X-Request-ID: 4bf92f35-77b3-4daa-b3ce-929d0e0e4736' \
  -F 'file=@photo.jpg'
```

非法输入返回 400/413/415/422，上传超时返回 408，远程获取失败返回 502，
临时过载或模型不可用返回 503，内部推理失败返回 500，处理超时返回 504。
图片头无法读取或像素解码失败时返回 `400 invalid_image`，在 `reason` 中分别标记
`image_probe_failed` 或 `image_decode_failed`。截断 JPEG 仍严格拒绝。
单张图片超过人物处理上限返回 `422/age_estimation_limit_exceeded`。
请求级失败通过统一错误响应表达，临时过载附带 `Retry-After`。
年龄接口接受可选的 `X-Request-Timeout-Ms`，值为单个 1–9 位 ASCII 正整数，单位为毫秒。
服务在上传准入时取调用方预算与本地图片请求上限的较小值，并将同一截止时间传递到推理阶段。
省略该请求头时使用服务本地上限，字段不合法返回 `400 invalid_request_timeout`。

### 部署与离线评测

模型准备、推理配置和评测指标见 [年龄估计工程说明](docs/age-evaluation.md)。
容器构建会下载并校验固定模型，运行时使用本地模型。
权重与代码的许可和归属见 [模型说明](src/sonakit/capabilities/image_age_estimation/assets/README.md)。
模型估计值的误差需通过拍摄时真实年龄标签评测。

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

`POST /api/v1/video/thumbnail`，请求类型为 `application/json`。服务端先将 HTTP(S) 视频
写入有界暂存文件。`ffprobe` 选中第一条实际视频流，`ffmpeg` 从同一条流抽帧。
默认源文件上限为 256 MiB，超限返回 `413`。解码预算按对齐后的宽高计算，服务硬上限为
9,437,184 像素，超限返回 `422 video_decode_limit_exceeded`。用完后会释放暂存空间。

| 字段 | 必填 | 默认值 | 规则 |
|---|---:|---|---|
| `video_url` | 是 | - | 服务端可访问的 HTTP(S) 视频 URL |
| `prefer_first_frame` | 否 | `true` | 优先尝试 0.1、0.3、0.5 秒处的帧 |
| `fallback_random_window_seconds` | 否 | `3.0` | 0.1-3.0 秒的早期随机兜底窗口 |
| `max_output_width` | 否 | `1080` | 320–1080 px，结合服务端宽高上限等比缩小 |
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
`X-Source-Duration-Seconds`。JPEG 硬上限为 8 MiB。若首次编码超限，服务会在同一时间点
缩小尺寸并降低质量重试一次。仍无法得到限额内的 JPEG 时返回 `502 video_output_too_large`。
缺少 `ffprobe` 或 `ffmpeg` 时服务会在启动阶段失败。远端视频不可用或无法处理时返回
`502`。排队、探测和抽帧共享默认 60 秒处理截止时间，超时返回 `504`。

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
| `SONAKIT_NUDITY_MODEL_PATH` | 未设置，使用应用包内 `640m` 模型 |
| `SONAKIT_AGE_MODEL_DIR` | 未设置，使用包内固定模型；指定目录仍校验相同清单 |
| `SONAKIT_IMAGE_REQUEST_TIMEOUT_SECONDS` | `45`，图片能力总时限 |
| `SONAKIT_VIDEO_THUMBNAIL_MAX_SOURCE_BYTES` | `268435456`，视频取源字节上限 |
| `SONAKIT_VIDEO_THUMBNAIL_MAX_DURATION_SECONDS` | `1800` |
| `SONAKIT_VIDEO_THUMBNAIL_MAX_OUTPUT_WIDTH` | `1080` |
| `SONAKIT_VIDEO_THUMBNAIL_MAX_OUTPUT_HEIGHT` | `1920` |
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
