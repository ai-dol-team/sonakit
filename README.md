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

需要替换默认权重时，可通过 `SONAKIT_NUDITY_MODEL_PATH` 指向自行准备的模型，自定义权重使用与当前策略匹配的 640 px 输入。例如挂载其他 640 模型：

```bash
docker run --rm -p 62793:62793 \
  --mount type=bind,src=/absolute/path/to/640m.onnx,dst=/models/640m.onnx,readonly \
  -e SONAKIT_NUDITY_MODEL_PATH=/models/640m.onnx \
  sonakit:local
```


上游仓库的 [`LICENSE`](https://github.com/notAI-tech/NudeNet/blob/v3/LICENSE) 和 `LICENSE.md` 为 AGPL-3.0 文本，但 [`setup.py`](https://github.com/notAI-tech/NudeNet/blob/v3/setup.py) 标注 MIT。对外提供服务或分发镜像前，需要确认上游代码与模型权重的适用许可；不能仅根据包元数据认定其为 MIT。

## 图片疑似未成年人检测

`POST /api/v1/image/minors/detect` 接收一张照片，并返回对检出人脸的未成年人筛查结果。
能力发现标识为 `image_minor_detection`，OpenAPI 操作为 `detect_suspected_minors_in_image`。
固定使用 **YOLOv8x person/face + 官方 MiVOLO v2**，在本机进行 CPU FP32 人脸与人体联合推理。
按文件实际内容识别 **JPEG、PNG、静态 WebP、静态 HEIC/HEIF**，可直接上传手机相册原图。
HEIC/HEIF 支持本镜像的 libheif/HEVC 解码器能打开的单张主图。其它图片接口的输入和输出格式见各自契约。

| 请求 Content-Type | 请求体 |
| --- | --- |
| `multipart/form-data` | 一个名为 `file` 的二进制部件，可省略文件名 |
| `application/octet-stream`、`image/jpeg`、`image/png`、`image/webp`、`image/heic`、`image/heif` | 图片原始字节 |
| `application/json` | `{"source":{"type":"base64","data":"..."}}`，其中 `data` 为标准带填充的 Base64 |
| `application/json` | `{"source":{"type":"url","url":"https://example.org/photo.jpg"}}` |

四种来源共用图片字节、像素和边长上限。Base64 的 20 MiB 图片使用最多 27,962,028 字节
的编码数据，JSON 额外有 4 KiB 开销预算。请求使用未压缩的 HTTP 请求体。
URL 可指向任意符合网络边界的公网域名或公网 IP。下载使用直连 HTTPS 443，并校验证书、
主机名及实际连接地址。服务拒绝非公网地址、重定向、带凭证的 URL 及 HTTP 内容编码，
下载禁用 Cookie 和环境代理。签名 URL 的路径和查询编码会保留。
部署可通过出站网络策略进一步隔离内部路由。日志省略完整 URL、签名参数和图片字节。

```bash
curl --fail-with-body -X POST http://localhost:62793/api/v1/image/minors/detect \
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
  "decision": "no_minor_detected",
  "age_threshold": 18,
  "suspected_below": 18,
  "adult_from": 18,
  "face_count": 1,
  "unassessed_person_count": 0,
  "analysis_complete": true,
  "coverage": "detected_faces_and_persons",
  "inference_mode": "face_body",
  "reasons": [],
  "faces": [
    {
      "box": [120, 80, 100, 130],
      "detection_score": 0.94,
      "reasons": [],
      "estimated_age": 19.6
    }
  ],
  "model_version": "yolov8x-onnx-rect-person-face-b3d071a+mivolo-v2-e8bdd8a-face-body-fp32",
  "policy_version": "yolov8x-mivolo-v2-face-body-screening-v1-<policy-digest>",
  "policy_calibrated": false
}
```

### 结果与决策边界

完成筛查的图片返回 HTTP 200，`decision` 是整图筛查结论。

| `decision` | 判定规则 |
| --- | --- |
| `minor_suspected` | 至少一张可信人脸估龄低于 `suspected_below`，已取得的疑似证据优先 |
| `no_minor_detected` | 至少一张可信人脸，检出的人体均有可评估人脸，扫描与估龄完成，所有估龄均达到 `adult_from` |
| `inconclusive` | 无可评估人脸、可信人脸质量不足、估龄落入灰区或已知扫描覆盖不足，且没有疑似命中 |

`inconclusive` 的原因通过 `reasons` 及各脸的 `reasons` 返回。调用方可请求更合适的照片或转复核。
输入错误使用 400/413/415/422，取源失败使用 502，推理故障或资源不足使用 503，超时使用 504。
错误体包含 `code`、`detail` 和 `request_id`，已有筛查诊断时附带 `diagnostics`。

`face_count` 统计检出并经去重的人脸，`unassessed_person_count` 记录没有关联人脸的人体。关联人脸质量不足时，具体原因记录在该人脸中。`analysis_complete` 表示检测和检出人物估龄是否全部完成。年龄灰区可以在
`analysis_complete=true` 时产生 `inconclusive`。无可信人脸时也返回 `inconclusive`。
`box` 是方向校正后的原图 `[x,y,width,height]` 像素坐标。
`estimated_age` 保存模型的有限回归输出，未能估龄时为 `null`。

成年界线为 18 岁。`suspected_below` 与 `adult_from` 可独立校准，二者之间的年龄区间返回
`inconclusive`。初始基线的两项均为 18，响应标记 `policy_calibrated=false`。
现有生产图片没有真实年龄标签，因此这组默认值保留未校准状态。带拍摄时年龄标签的数据评测
会同时统计整图漏放、成年人误报和无法评估率，再在独立测试集验证选定策略。

通过 `SONAKIT_MINOR_DETECTION_POLICY_PATH` 指向部署时固定的 AgePolicy JSON 文件。
服务启动时验证并加载一次，策略内容的 SHA-256 摘要进入每次响应的 `policy_version`。
年龄阈值、候选分数、最小人脸尺寸与清晰度等实际部署参数与评测参数使用同一模型。
校准和独立评测命令见 [标注评测流程](docs/age-evaluation.md)。

### 检测与估龄

- 使用官方固定版本的 YOLOv8x person/face 权重，同时检测人体与人脸。
  默认置信度 0.4、按类别 NMS IoU 0.7，按官方单图矩形预处理：长边缩放至 640，
  短边按步长 32 做最小填充。ONNX 支持动态空间尺寸。
  完整照片作为一次检测输入，最多保留 256 个对象、评估 32 张人脸。
- 构建阶段通过固定版本的 PyTorch、Ultralytics 和 ONNX 导出检测模型。
  源权重和去除时间戳后的 ONNX 产物均校验 SHA-256。服务运行时使用 ONNX Runtime CPU，
  导出工具属于独立依赖组。导出过程在独立进程执行。
- 使用 MiVOLO 官方 `assign_faces` 完成人脸与人体的一对一关联。
  MiVOLO v2 同时接收真实人脸裁剪与对应人体裁剪，人体裁剪按官方规则屏蔽其他人物和脸部。
  无配对人体或人体裁剪不可用时，由同一 MiVOLO 双路模型使用官方缺失模态输入。
- 人脸最低短边为 32px，并检查裁剪区域的清晰度与曝光。眼鼻几何、双眼距离、
  倾斜角和整图固定面积占比不作为准入条件。各门槛均属于可校准策略。
- 检出的人体若没有可评估的人脸，整图记录 `person_without_assessable_face`，
  在缺少疑似命中时返回 `inconclusive`。小目标的漏检与误检由带真实年龄标签的整图评测统计。

`coverage=detected_faces_and_persons` 表示结果覆盖本次检测到的人脸和人体。
`body_box` 记录人脸配对人体的原图坐标，空值表示没有配对人体。
`analysis_complete` 要求检测与全部可信人物评估均完成。已取得的疑似证据优先返回。
该服务输出疑似筛查结论，响应中的模型版本、策略版本和未校准标记帮助调用方追踪实际配置。

### 固定依赖、离线准备与部署

使用 Python 3.11（依赖支持范围 3.11–3.12），核心版本按官方要求固定：
`torch==2.5.1`、`torchvision==0.20.1`、`timm==0.8.13.dev0`、
`transformers==4.51.0`、`accelerate==1.8.1`；全部依赖记录于 `uv.lock`。
Linux 使用 PyTorch 官方 CPU wheel 索引，避免默认安装 CUDA 运行库。

官方推理所需源文件按固定 revision 原样保存在 `vendor/mivolo-runtime`，
通过独立的本地源码包正常安装。包元数据由本项目维护，上游实现文件不修改。
YOLO 导出依赖固定在 `model-export` 依赖组，运行时以 ONNX Runtime 执行检测。
HF 模型类通过静态 import 使用，不调用 `AutoModel` 或 `trust_remote_code=True`。
模型配置、处理器配置、Safetensors 权重与源码均校验固定 SHA-256；权重加载时强制
`local_files_only=True`、`use_safetensors=True`，任何缺失/多余/不匹配的参数都会使启动失败。

```bash
uv sync --python 3.11 --frozen --all-groups
uv run python scripts/download_nudity_model.py
uv run python scripts/download_age_models.py
uv run --group model-export python scripts/export_minor_detector.py \
  --directory src/sonakit/capabilities/image_minor_detection/assets \
  --manifest src/sonakit/capabilities/image_minor_detection/assets/manifest.json
uv run uvicorn sonakit.app:app --host 0.0.0.0 --port 62793
```

MiVOLO v2 权重 revision 为 `e8bdd8aec21ae468cbfe73b41f52550105ad8fbf`，
MiVOLO 代码 revision 为 `37475e3f8818b5f22448003feec3e64b01bfb188`。
MiVOLO 权重和配置约 115.1 MB，YOLO 源权重约 136.7 MB，构建时生成约 272.7 MB 的 ONNX。
下载产物在校验后原子替换，运行时包仅包含 ONNX 和 MiVOLO 所需文件。
模型二进制不提交 Git，Docker 模型阶段会准备并打包；重启容器不需要联网。
代码在 Git 中固定，准备阶段和运行时均验证其完整性。

```bash
docker build -t sonakit:local .
docker run --rm -p 62793:62793 sonakit:local
```

Docker 镜像设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 和禁用 HF telemetry。
所有人脸检测、质量检查和年龄估计在本地执行，不把图片发送到第三方或云端 API。
年龄接口通过共享 I/O 预算接收数据。multipart 请求在内存中流式读取一个 `file`
部件。文件最多 20 MiB，额外 multipart 开销最多 64 KiB，单个 part 的原始头部最多
8 KiB。上传受请求总时限和读空闲保护约束，超时返回 `408` 并释放资源。
推理过程中不把图片、裁剪或年龄写入应用日志或持久化文件。
如需挂载同一组固定权重，可设置 `SONAKIT_AGE_MODEL_DIR=/models/age`；目录内仍必须通过
相同清单校验。每个 worker 加载一套模型并预热。

上传完成后先探测图片尺寸，再按压缩字节数、像素、位深与透明通道申请内存。
普通图片、年龄检测、裸露检测和视频抽帧使用共享调度器。上传和下载占用 I/O 预算，
解码及推理占用计算与内存预算。容器通过 CPU 和内存配额确定单副本容量，Gunicorn
固定单 worker。资源读数失效时采用串行计算和有界的内存预算。

图片入口使用 `SONAKIT_IMAGE_REQUEST_TIMEOUT_SECONDS` 建立绝对截止时间，覆盖上传、
取源、排队、探测与处理。队列或当前资源不足时返回 `503 / resource_busy`，`reason`
标识拒绝原因。临时过载附带 `Retry-After`。已开始的原生工作结束后释放额度。
普通图片和二维码处理中，原生调用返回时已超过时限会得到 `504 / image_processing_timeout`。
入站空闲或读取超时返回 `408 / upload_timeout`。筛查超时保留已取得的疑似证据，否则
返回 `504 / minor_detection_timeout`。URL 取源超时返回 `504 / image_url_timeout`，重定向或
远端响应错误返回 `502 / image_url_fetch_failed`，下载字节超限返回 `413`。

### 许可与验证范围

历史手机样本和混合负载数据见 [本地验证记录](docs/image-age-validation.md)；其中旧检测器的数据不代表当前 YOLO 版本。
实岁标签、身份隔离、质量门槛校准和独立验收见 [标注评测流程](docs/age-evaluation.md)。
跨能力动态并发的实现和容器复测见 [共享资源调度设计](docs/resource-scheduler-design.md)。

YOLO 检测权重按 AGPL-3.0 记录，MiVOLO 仓库代码使用 Apache-2.0。锁定版本的 MiVOLO v2 权重按
**CC-BY-NC-4.0** 记录，商用前应确认该版本权重的授权。 [锁定版本与许可](src/sonakit/capabilities/image_minor_detection/assets/README.md)
保留作者归属和许可证，详见
[`image_minor_detection/assets/README.md`](src/sonakit/capabilities/image_minor_detection/assets/README.md) 与
[`vendor/mivolo-runtime/README.md`](vendor/mivolo-runtime/README.md)。

`uv run pytest tests/test_image_minor_detection.py tests/test_age_model_download.py` 包括契约/逻辑测试、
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
多人图、小脸和不同拍摄条件，并连同无法评估率、覆盖率和置信区间报告结果。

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
写入有界暂存文件，再由 `ffprobe` 和 `ffmpeg` 使用同一个可定位的数据源。默认源文件
上限为 256 MiB，超限返回 `413`。用完后会释放暂存空间。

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
| `SONAKIT_NUDITY_MODEL_PATH` | 未设置，使用应用包内 `640m` 模型 |
| `SONAKIT_AGE_MODEL_DIR` | 未设置，使用包内固定模型；指定目录仍校验相同清单 |
| `SONAKIT_IMAGE_REQUEST_TIMEOUT_SECONDS` | `45`，图片能力总时限 |
| `SONAKIT_VIDEO_THUMBNAIL_MAX_SOURCE_BYTES` | `268435456`，视频取源字节上限 |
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
