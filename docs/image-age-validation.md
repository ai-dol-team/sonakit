# YuNet + MiVOLO v2 本地验证记录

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
  人群差异、校准效果及生产负载 P95；固定年龄灰区属于未经校准的启发式策略。
- NASA 公共领域成年人物示例及其合成多人图只证明模型链路可运行，不能证明年龄准确率。
  疑似未成年、临界年龄等决策分支由逻辑测试验证，不作为真实未成年人识别效果证据。
- 质量中的姿态检查只是 YuNet 眼鼻关键点几何代理，不是真实头姿估计。
  真实示例旋转约 30–50°时，关键点可能仍呈近水平，导致该门控漏判；
  一张 60°图触发门控的测试通过并不能消除此缺口。
- 只覆盖已检出人脸；没有人体覆盖、专用遮挡、活体或分布外识别。
  `analysis_complete=true` 不保证发现所有人物，`no_minor_detected` 不保证整图没有未成年人。
- 本次实际验证平台为本机 macOS arm64 / Python 3.11 和 Docker Linux aarch64 / Python 3.11。
  Python 3.12 及 Linux x86_64 未实际运行验证。
- MiVOLO v2 官方仓库/权重标注 CC-BY-NC-4.0，商用需另获授权；本次未采购授权。

只读容器中的 ONNX Runtime 出现过无法持久化 telemetry device ID 的警告，随后使用
内存 ID，功能测试全部通过；外部网络由 Docker 禁用。自动化测试另有现存
Starlette/httpx 弃用提示，不影响功能。

## 重跑与证据

完整命令见主 README 的“图片年龄检测 / 验证范围”。黑盒入口：

- `scripts/test_age_docker.py`
- `scripts/test_docker_regression.py`

本次宿主机日志（临时目录，不提交 Git）：

- `/tmp/sonakit-age-validation/docker-mivolo-final.log`
- `/tmp/sonakit-age-validation/docker-age-blackbox-final.log`
- `/tmp/sonakit-age-validation/docker-age-blackbox-image.json`
- `/tmp/sonakit-docker-regression-final.log`
- `/tmp/sonakit-age-validation/final-source-verification.json`
