# SonaKit

SonaKit 是一个通用能力服务平台。项目采用 API First 和单点能力服务化设计，每个 capability 拥有独立的 HTTP 契约、参数模型、处理服务和运行时检查。

当前版本提供：

- 多语言动态文本图片水印
- JPEG、PNG、WebP 图片压缩
- JPEG、PNG、WebP 格式转换
- 本地裸露部位检测与指定区域黑色遮挡
- 本地人物年龄估计与疑似未成年人检测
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

`POST /api/v1/image/minors/detect` 使用固定 YOLOv8x person/face 和官方 MiVOLO v2，
对照片中的有效人物进行年龄筛查。能力标识为 `image_minor_detection`。
输入支持静态 JPEG、PNG、WebP 和支持的 HEIC/HEIF 主图，格式按实际字节识别。

| Content-Type | 请求体 |
| --- | --- |
| `multipart/form-data` | 一个名为 `file` 的二进制部件 |
| `application/octet-stream` 或支持的图片媒体类型 | 图片原始字节 |
| `application/json` | `{"source":{"type":"base64","data":"..."}}` |
| `application/json` | `{"source":{"type":"url","url":"https://example.org/photo.jpg"}}` |

URL 必须直连公网 HTTPS 443，并通过证书和实际连接地址检查；拒绝重定向、私网地址、
带凭证 URL 及 HTTP 内容编码。图片默认最多 20 MiB、4000 万像素、单边 16384px。
同一字节内容的四种输入使用同一条解码和推理链路。方向、ICC、透明通道及手机图片
主图规范化沿用共享图片处理流程。

### 年龄配置与判定

年龄界线只在 [`Settings.minor_age_threshold`](src/sonakit/core/config.py) 配置，
代码默认 **18**，通过环境变量 `SONAKIT_MINOR_AGE_THRESHOLD` 覆盖，允许 1–122 的整数。
本仓库 `docker-compose.yml` 的部署配置为 **15**，容器默认资源为 4 CPU、16 GiB。
环境变量在进程启动时读取，修改后重启服务生效；请求体不接受年龄阈值覆盖。

```bash
docker compose up --build
# 使用同一镜像显式配置业务年龄界线：
docker run --rm -p 62793:62793 --cpus=4 --memory=16g --memory-swap=16g \
  -e SONAKIT_MINOR_AGE_THRESHOLD=15 sonakit:local
```

完成筛查返回 HTTP 200，唯一整图结论字段为 `has_suspected_minor`：

- 任一实际评估人物的**原始估龄小于生效阈值**，返回 `true`。
- 其余情况返回 `false`，包含零有效人物的情况。
- 比较发生在年龄四舍五入之前。例如阈值 15 时，14.999 命中，15.000 不命中。
- `false` 表示本次有效目标中未检出疑似未成年人，不能解释为确认所有人物的真实年龄。

```json
{
  "has_suspected_minor": false,
  "age_threshold": 15,
  "width": 800,
  "height": 600,
  "evaluated_person_count": 1,
  "skipped_person_count": 0,
  "persons": [
    {
      "face_box": [100, 80, 100, 120],
      "body_box": [30, 40, 350, 550],
      "face_score": 0.95,
      "body_score": 0.97,
      "estimated_age": 19.6,
      "inference_mode": "face_body",
      "skip_reason": null
    }
  ],
  "model_version": "yolov8x-onnx-rect-person-face-b3d071a+mivolo-v2-e8bdd8a-face-body-fp32",
  "policy_version": "yolov8x-mivolo-v2-person-screening-v2-<configuration-digest>"
}
```

坐标均为方向校正后原图的 `[x,y,width,height]`。关联的人脸与人体只返回一个人物。
`evaluated_person_count` 统计真正取得估龄的人物，`skipped_person_count` 统计跳过的人物；
两者之和等于 `persons` 长度。零评估通过计数明确表达，不再作为第三种业务状态。
人脸、人体检测分数仅表示目标检测分数，不作为年龄概率。

### 目标范围与输入模态

检测输入长边缩放至 640、短边按步长 32 最小填充，默认检测分数 0.4、按类别 NMS IoU 0.7。
使用官方 `assign_faces` 做一对一关联，再按旧镜像目标范围决定是否参与判定：

| 对象 | 面积占方向校正后整图的比例 |
| --- | --- |
| 人脸 | 至少 1.5% |
| 人体 | 至少 10% |

同一人物任一对象达到门槛即可参与。过滤不提前删除检测框，全部原始框仍参与关联及人体
遮挡处理；小脸可以作为符合人体面积门槛的人物的联合输入。纯小目标人物跳过，
`skip_reason=below_area_threshold`。目标范围可通过启动时固定的
`SONAKIT_MINOR_DETECTION_POLICY_PATH` JSON 配置，只包含
`min_detection_score`、`min_face_area_ratio`、`min_person_area_ratio`。
年龄界线独立来自 `Settings`，与目标范围共同进入响应的策略摘要。

可用人脸和人体联合估龄；缺少人体时使用官方缺失人体输入；缺少人脸时使用官方缺失人脸
输入进行人体估龄。`inference_mode` 如实记录 `face_body`、`face_only` 或 `body_only`。
人体裁剪按官方规则屏蔽脸部及其他人物；短边小于 50px 或屏蔽后剩余非零比例小于 0.4
时，该人体裁剪不可用。人脸与人体输入均不可用时跳过，`skip_reason=no_usable_crop`。
跳过人物的 `estimated_age` 和 `inference_mode` 均为 `null`。

不添加人脸清晰度、曝光、眼鼻几何或倾斜角硬门槛；没有关联人脸的人体可独立估龄。
不使用年龄灰区、双年龄阈值、检测器回退或兼容字段。

### 工程错误与资源控制

图片、裸露检测、视频和年龄推理共用有界资源调度器。模型加载一次并预热；
ONNX Runtime、PyTorch 及 OpenCV 的原生线程受控，生产 Gunicorn 使用一个 worker。
一次筛查最多关联 256 个检测对象、估龄 32 个符合范围的人物。
预算超限返回 `503/resource_busy`，不截断后返回 `false`。

非法输入返回 400/413/415/422，远端获取失败返回 502，过载或模型故障返回 503，
处理超时返回 504，入站读取超时返回 408。模型故障、无效年龄输出和超时均不包装成
业务 `false` 或带部分人物结果的成功响应。临时过载附带 `Retry-After`。

### 离线准备与验证

```bash
uv sync --python 3.11 --frozen --all-groups
uv run python scripts/download_nudity_model.py
uv run python scripts/download_age_models.py
uv run --group model-export python scripts/export_minor_detector.py \
  --directory src/sonakit/capabilities/image_minor_detection/assets \
  --manifest src/sonakit/capabilities/image_minor_detection/assets/manifest.json
SONAKIT_MINOR_AGE_THRESHOLD=15 uv run uvicorn sonakit.app:app --host 0.0.0.0 --port 62793
```

Docker 自动下载并核验固定源权重，在断网构建步骤导出动态 ONNX 并校验固定摘要。
构建完成后删除 `.pt` 源权重和导出工具依赖；运行时只有 ONNX Runtime 检测路径，
MiVOLO 使用固定源码、官方处理器和本地 Safetensors，不执行远程动态代码或模型下载。
二进制不提交 Git。模型、处理器及源码的大小、SHA-256 与来源由
[固定清单](src/sonakit/capabilities/image_minor_detection/assets/manifest.json) 记录。
权重与代码的许可和归属见 [模型说明](src/sonakit/capabilities/image_minor_detection/assets/README.md)。

评测使用 [标注评测流程](docs/age-evaluation.md)，人物真实年龄标签与独立身份分区用于
衡量整图误报、漏检及零评估情况。未经人工核验的疑似素材不能被直接判定为正确命中或误报。
历史三态 18 岁版本的结果见 [历史验证记录](docs/yolo-minor-screening-validation.md)，
该记录不代表本次两态、可配置阈值实现的验收。本次开发按要求暂不运行最终测试或重新部署。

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
