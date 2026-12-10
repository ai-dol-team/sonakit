# YuNet + MiVOLO v2 历史本地验证记录

本文记录历史镜像的实验结果。当前年龄 API 契约见 README，本文中的旧接口、字段和命令仅对应所记录的历史镜像。

## 静态手机照片输入验证

在 2026-12-10 的 `sonakit:age-photo-local` 镜像上，通过 Gunicorn 单 worker 和
Linux arm64 cgroup v2 验证。容器配置 4 vCPU、2 GiB，禁用外网，根文件系统只读。
镜像安装 Pillow 13.0.0、pillow-heif 1.9.0 和 libheif 1.23.7。照片在容器内通过
HTTP 上传。公开设备样本通过只读挂载提供。

| 样本 | HTTP 结果 |
| --- | --- |
| iPhone 8 Plus 的竖拍 HEIC，带 ICC 和 EXIF 方向 6 | 200，3024×4032 |
| iPhone 13 Pro 的 HEIC，含深度图和 Apple HDR 增益图 | 200，4032×3024，使用主图 |
| iPhone 15 Pro/iOS 18 的 HDR 增益图 HEIC | 200，3024×4032，使用主图 |
| iPhone 12 mini Live Photo 的 HEIC 和配对 MOV | 静态主图 200，3024×4032。MOV 返回 415 |
| 4000×3000 JPEG 及 HEIC，各放置跨分块、底部和右下角小脸 | 200，完整分析，3 张脸均映射到预期原图位置 |
| 8000×6000 HEIC，有效负载约 8.3 MiB | 413，像素超限 |
| 多主图 HEIC、损坏 HEIC、合成 HEIF 序列、合成 DNG | 分别为 400、400、400、415 |

镜像测试使用 [pillow-heif 上游测试样本](https://github.com/bigcat88/pillow_heif/tree/v1.9.0/tests/images)、
[libheif iOS 18 样本](https://github.com/strukturag/libheif/issues/1190)、
[PhotoPrism iPhone 12 mini 样本](https://dl.photoprism.app/samples/Brands/Apple/Apple%20iPhone%2012%20mini/)
及 [48 MP HEIC](https://github.com/bigcat88/pillow_heif/blob/v1.9.0/benchmarks/image_large.heic)。
真实镜像自拍及 10 位 PQ、HLG 手机原图尚缺样本。对应的镜像和 10 位色调映射由合成
编码覆盖。Apple 增益图样本验证 SDR 主图输入。人脸年龄准确率需用独立的业务标签验证。

### 混合负载

保持一笔慢上传悬挂，发起三轮，每轮同时提交 4 张小 JPEG 和 4 张真实 12 MP HEIC。
默认上传限额为 4。24 笔中 9 笔成功且分析完整，15 笔因上传名额已满收到 503，整体
HTTP P95 为 3.046 秒。慢上传挂起时先发的一笔小 JPEG 用时 622 ms。worker 进程
`VmHWM` 峰值为 1,526,808 KiB（约 1.46 GiB）。

| 成功请求 | 排队中位数 / P95 | 解码中位数 / P95 | HTTP 中位数 / P95 |
| --- | --- | --- | --- |
| JPEG，3 笔 | 0 / 0 ms | 1 / 2 ms | 601 / 641 ms |
| HEIC，6 笔 | 580 / 1559 ms | 383 / 456 ms | 2336 / 3049 ms |

这是本地小样本突发测试。解码计时包括色彩规范化。排队计时从元数据检查完成开始，
到取得解码和推理名额为止。按请求 ID 可关联 `age.image.decoded`、
`age.inference.admitted` 与 HTTP 完成日志。使用
[`scripts/test_age_photo_docker.py`](../scripts/test_age_photo_docker.py) 重跑。
将脚本目录、`astronaut.png` 和上述样本目录只读挂载，传入
`--fixture /astronaut.png --photos /photos`。增加 `--benchmark` 运行混合负载。

## 图片资源上限与小脸回归

用 `sonakit:age-production-local` 镜像
（`sha256:28eb0582048ad891d5508bb82c45c4e9f76f7583e65f2eb8131a1fc976299057`）
在 Linux arm64、4 vCPU、2 GiB、单 worker 下通过真实 HTTP 接口复测。

### 分块几何与检测召回

4000×3000 和 3000×4000 都使用 20 个原始尺度分块。每个方向覆盖首尾图边，
相邻分块的最小重叠宽度为 280 px，足以容纳跨缝的 64×64 px 框。
独立的检测回归把带人工标注的一张 NASA 正脸缩放后置于四角、底部和跨分块位置。
纵图以 EXIF 方向 6 存储，评估框用方向校正后的坐标。每个宽度在两个方向各测试六个
位置，以 IoU ≥ 0.5 做一对一匹配。

| 标注脸框宽度 | 命中 / 标注 | 召回 |
| --- | --- | --- |
| 12 px | 0/12 | 0% |
| 16 px | 2/12 | 16.7% |
| 20 px | 6/12 | 50% |
| 24、32、48、64、80、96 px | 每档 12/12 | 每档 100% |

双值契约复测中，6 张图均执行原始尺度扫描，整体命中 80/108，重复框和额外检测框均为 0。
匹配框中心误差 P95 为 7.43 px。80 个匹配框中 56 个未满足估龄质量条件，6 张图均返回
`422 / minor_detection_face_quality`。36 张脸的拥挤图返回 32 个匹配框，重复框为 0，
以 `503 / minor_detection_coverage` 标记 `face_limit_exceeded`。
24 px 是本地合成样本上六处全检出的最小实测宽度。业务最小可检出尺寸仍需多身份、真实
自拍和合照标定，估龄质量门槛和检测召回各自验收。

在 Linux arm64、4 vCPU、3 GiB 下补测 7900×5000 JPEG。39.5 MP 图使用 20 个降尺度分块，
最小重叠 220 px，几何覆盖达到图边，命中 16/18。24 px 脸框命中 4/6，
48 和 96 px 各命中 6/6。无重复框，中心误差 P95 为 6.08 px。
HTTP 返回 `503 / minor_detection_coverage`，诊断报告 `detection_budget_exceeded`。

| NASA 素材变体 | 框匹配 | 已匹配且无估龄值 | 重复框 / 额外框 | 中心误差 P95 | HTTP |
| --- | --- | --- | --- | --- | --- |
| 原图 | 1/1 | 0/1 | 0/0 | 7.91 px | 200 |
| 亮度乘以 0.2 | 1/1 | 0/1 | 0/0 | 8.54 px | 200 |
| 高斯模糊半径 10 px | 1/1 | 1/1 | 0/1 | 0.71 px | 422 |
| 遮盖下半脸 | 1/1 | 0/1 | 0/0 | 8.08 px | 200 |
| 左边缘的两张重叠脸 | 2/2 | 0/2 | 0/0 | 12.97 px | 200 |

亮度变化和下半脸遮挡这两个变体仍得到估龄值。覆盖素材只有一张标注正脸及其变体。
真实侧脸、不同肤色和光照、自然遮挡、多人场景及 18 岁阈值两侧的年龄风险仍待业务集验证。
按人标注条件后，同一评测脚本可报告各组召回、无法估龄率、坐标误差和独立身份数。
[标注与验收方法](age-evaluation.md)

```bash
docker build -t sonakit:minor-detection-final .
docker run --rm --cpus 4 --memory 3g --network none --read-only \
  --tmpfs /tmp:rw,nosuid,noexec,size=128m \
  --mount "type=bind,src=$PWD/scripts,dst=/checks,readonly" \
  --mount "type=bind,src=$PWD/tests/fixtures/age/astronaut.png,dst=/astronaut.png,readonly" \
  sonakit:minor-detection-final python /checks/test_age_capacity_docker.py \
  --fixture /astronaut.png --coverage-only --near-pixel-limit
```

### 资源边界复测

文件超过 20 MiB、像素超过 40 MP 或单边超过 16,384 px 分别触发 413。
下表保留该容器的默认上传和推理调度配置。批次 P95 含快速拒绝和排队，采用最近秩。

| 请求类型 | HTTP 200 | HTTP 503 | 分析完整 / 请求 | HTTP P95 |
| --- | --- | --- | --- | --- |
| 512×512 JPEG | 3 | 0 | 3/3 | 0.700 秒 |
| 12 MP 拥挤 JPEG | 3 | 0 | 0/3 | 1.103 秒 |
| 30.24 MP JPEG | 0 | 3 | 0/3 | 0.003 秒 |
| 39.5 MP JPEG | 0 | 3 | 0/3 | 0.002 秒 |
| 39.5 MP 带透明通道 PNG | 0 | 3 | 0/3 | 0.001 秒 |
| 小 JPEG、拥挤 JPEG、39.5 MP JPEG 与慢上传混合 | 5 | 13 | 3/18 | 2.483 秒 |

混合测试发起三批，每批六笔并发，测试期间持续保持一笔慢上传。13 笔 503 中
9 笔遇到上传名额不足，4 笔遇到解码内存预算不足。串行大图 503 均由内存预算触发。
混合测试 worker 进程峰值 RSS 为 1,201,992 KiB（约 1.15 GiB）。慢上传结束后
普通小图返回 200，分析完整。该内存配置下，图片通过公开输入上限校验后仍可能收到 503。

以下命令用当前版本复跑资源边界场景。脚本输出逐图和汇总 JSONL。

```bash
docker run --rm --cpus 4 --memory 2g --network none --read-only \
  --tmpfs /tmp:rw,nosuid,noexec,size=128m \
  --mount "type=bind,src=$PWD/scripts,dst=/checks,readonly" \
  --mount "type=bind,src=$PWD/tests/fixtures/age/astronaut.png,dst=/astronaut.png,readonly" \
  sonakit:minor-detection-final python /checks/test_age_capacity_docker.py --fixture /astronaut.png
```

另用 4 vCPU、3 GiB 的最终镜像验证单张 39.5 MP JPEG。HTTP 返回 200，用时
1.183 秒，worker 峰值 RSS 为 1,254,316 KiB。全图需要降尺度，响应包含
`detection_budget_exceeded` 和 `analysis_complete=false`。

## 2026-11-30 模型与服务验证

验证日期：2026-11-30。实现与功能链路通过验证；本记录不代表业务年龄准确率验收。

## 最终镜像与环境

- 镜像：`sonakit:mivolo-v2`
- 镜像 ID：`sha256:4b6fade2f51c00f4a1481231fa7e4c0c1661bb752bd21d31c7e9f1373c0f2a2b`
- Docker 平台：Linux aarch64，Python 3.11.18，默认用户 `sonakit` / UID 10001。
- 测试约束：`--network none --read-only --tmpfs /tmp:rw,nosuid,noexec,size=128m`。
- 服务：真实 Gunicorn、单 worker、`uvicorn.workers.UvicornWorker`。
- 核心依赖：torch 2.5.1、torchvision 0.20.1、timm 0.8.13.dev0、transformers 4.51.0。
- 模型：YuNet 2023mar + 官方 MiVOLO v2，CPU FP32，人脸模式。

两组黑盒测试均在上述同一个最终镜像上执行，脚本和示例图只读挂载，图片不发送到外网。
容器已清理，镜像保留在本地。另用镜像默认 CMD 启动验证了健康检查，没有发布宿主机端口。
镜像内 provider、service、router、upload、models、模型清单和配置文件的哈希与工作树一致。

## 验证结果

| 验证 | 结果 | 说明 |
| --- | --- | --- |
| 项目自动化测试 | 233 项通过 | 包括契约、决策、并发、资源边界、上传解析与真实模型测试 |
| 年龄功能 Docker 黑盒 | 26/26 通过 | 真实模型和生产 HTTP 服务，退出码 0 |
| 现有能力 Docker 黑盒 | 32/32 通过 | 真实字体、模型及 ffmpeg，退出码 0 |
| 默认 Docker CMD 健康检查 | 通过 | 非 root、禁网、只读根文件系统 |
| Docker 构建阶段离线模型预热 | 通过 | builder 和最终 runtime 均使用 `RUN --network=none` |
| 本机干净非 editable 安装 | 通过 | 独立虚拟环境中的安装包实际加载官方权重，断网推理 |
| 安装包校验 | 通过 | 官方权重、配置、许可证及原样上游源码哈希检查 |
| Ruff / 依赖锁 / 已安装依赖检查 | 通过 | `ruff check`、`uv lock --check`、`uv pip check` |

年龄黑盒覆盖：PNG/JPEG/WebP 的单脸与多人脸、无脸、模糊、小脸、关键点几何门控、
EXIF 方向与原图坐标、损坏/空文件/不支持格式、上传大小/边长/像素上限、动画 WebP、
缺文件、请求 ID、OpenAPI、人脸/分块/时间预算、并发 503 及恢复、缺权重启动失败。

回归黑盒覆盖：平台发现和 OpenAPI、全部 14 种声明语言水印、三格式压缩与转换、
透明度保留、二维码生成识别往返、真实 NudeNet 检测与遮挡、真实 ffprobe/ffmpeg 的
两种视频抽帧策略及错误路径。测试视频在容器中生成，仅通过容器回环 HTTP 提供。

## 上传与模型接入检查

年龄上传使用公开的 python-multipart 0.0.32 API 直接解析 `request.stream()`，
在读取前取得并发名额。只接受一个 `file`，文件、整体 body、原始 part 头和上传时长
均有边界；不使用默认 UploadFile 临时文件。超过 1 MiB 的上传在禁止临时文件 API 的
测试中通过；另覆盖逐字节分块、截断、断连、伪边界、头部空格、精确大小及模糊头部。

MiVOLO 实现文件按固定 revision 原样打包，准备阶段和运行时均检查 SHA-256。
通过静态类导入、`local_files_only=True`、Safetensors 和严格参数匹配加载；没有运行时
monkey patch、第三方源码修改、伪造模块、旧模型兼容分支或备用年龄模型。

预处理数值检查覆盖矩形裁剪、384×384 黑色 letterbox、BGR→RGB、缩放、ImageNet
归一化和 NCHW FP32。人体输入使用官方处理器的 `images=[None]` 缺失模态表示，
没有伪造人体裁剪，也没有启用人体辅助。年龄输出为回归值，不输出未成年概率。

## 尚未完成与已知覆盖缺口

- 尚无真实年龄标注的业务测试集。未测量未成年人整图漏放率、成年人误拦截率、
  人群差异、校准效果及生产负载 P95。按估计年龄 18.0 岁划分的策略仍待校准。
- NASA 公共领域成年人物示例及其合成多人图只证明模型链路可运行，不能证明年龄准确率。
  疑似未成年、临界年龄等决策分支由逻辑测试验证，不作为真实未成年人识别效果证据。
- 质量中的姿态检查只是 YuNet 眼鼻关键点几何代理，不是真实头姿估计。
  真实示例旋转约 30–50°时，关键点可能仍呈近水平，导致该门控漏判；
  一张 60°图触发门控的测试通过并不能消除此缺口。
- 当前覆盖范围为已检出人脸。全图人物覆盖、专用遮挡、活体和分布外识别仍待独立验收。
  `analysis_complete=true` 和 `has_suspected_minor=false` 均以该人脸覆盖范围为准。
- 本次实际验证平台为本机 macOS arm64 / Python 3.11 和 Docker Linux aarch64 / Python 3.11。
  Python 3.12 及 Linux x86_64 未实际运行验证。
- MiVOLO v2 官方仓库/权重标注 CC-BY-NC-4.0，商用需另获授权；本次未采购授权。

只读容器中的 ONNX Runtime 出现过无法持久化 telemetry device ID 的警告，随后使用
内存 ID，功能测试全部通过；外部网络由 Docker 禁用。自动化测试另有现存
Starlette/httpx 弃用提示，不影响功能。

## 重跑与证据

完整命令见主 README 的“图片疑似未成年人检测 / 许可与验证范围”。黑盒入口包括以下脚本。

- `scripts/test_age_docker.py`
- `scripts/test_docker_regression.py`

本次宿主机日志（临时目录，不提交 Git）：

- `/tmp/sonakit-age-validation/docker-mivolo-final.log`
- `/tmp/sonakit-age-validation/docker-age-blackbox-final.log`
- `/tmp/sonakit-age-validation/docker-age-blackbox-image.json`
- `/tmp/sonakit-docker-regression-final.log`
- `/tmp/sonakit-age-validation/final-source-verification.json`
