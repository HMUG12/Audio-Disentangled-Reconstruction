# 快速开始

目标是 10 分钟内第一次出声。本文只走最短路径；参数细节、训练与调参见 [guide.md](guide.md)。

## 1 选哪种安装方式

| 方式 | 一句话 | 什么时候选它 |
| --- | --- | --- |
| Windows 安装包 | 双击安装，自带运行环境与桌面启动器，开箱即用 | 只在本机使用、想省去配环境 |
| 源码运行 | 用 Python 直接跑服务，便于改代码与调试 | 开发、定制，或需要在其他平台跑推理 |
| Docker | 纯 HTTP 服务镜像，适合部署与隔离环境 | 服务器部署、不想污染本机环境 |

## 2 Windows 安装包

系统要求：Windows 10 1809 及以上，或 Windows 11；NVIDIA GPU 可选。

1. 下载安装包：无独立显卡选 CPU 版，NVIDIA 显卡选 GPU 版。两版共用同一 AppId，可原地覆盖升级，底模与声音档案保留。
2. 双击安装，接受许可协议。per-user 安装，无需管理员权限。
3. 首次启动依次经过：条款页 → 三步首启向导 → 预热页 → 启动器。
4. 在预热页设置本机账号密码并登录（不能沿用内置默认口令）。
5. 等待下载底模：压缩包约 2 GB，解压后约 4.35 GB；完成后加载引擎并进入启动器。
6. 从启动器打开新手控制台，即可开始合成；此后可完全离线运行。

当前正式版为「1.3.1（构建 4）」，测试包版本号为 `1.3.1-beta.150`。

### 静默安装

批量部署时用命令行安装：

```powershell
ADR-Studio-1.3.1-beta.150-x64-setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="安装目录"
```

`/DIR` 指向自定义安装目录；省略则使用默认的 per-user 路径。

## 3 源码运行

环境要求：Python 3.10+；Windows 推荐，其他平台可跑推理；NVIDIA GPU 可选。

```powershell
pip install -e ".[m1]"          # 基础依赖 + TTS 服务
pip install -e ".[m2]"          # 训练加速（LoRA / QLoRA，按需）
python -m adr.server --agree-terms   # 默认 127.0.0.1:9881
```

启动后打开 `http://127.0.0.1:9881/easy`。源码 / 服务形态没有登录页，也没有首启向导与预热页，底模按需下载。

## 4 Docker

容器版是纯 HTTP 服务镜像，无 WebUI，入口为 `python -m adr.server --addr 0.0.0.0 --port 9881`：

```bash
cd docker
docker compose up -d --build                                    # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build   # CUDA
curl http://127.0.0.1:9881/api/adr/v1/health
```

镜像标签为 `adr-server:1.3.1-beta.150-cpu` 与 `adr-server:1.3.1-beta.150-cuda`，compose 已按标签引用。CUDA 变体需要 NVIDIA 驱动与 Container Toolkit；无 GPU 时引擎回退 CPU。

## 5 第一次合成

### 用新手控制台

1. 打开 `http://127.0.0.1:9881/easy`。
2. 创建或选择一个声音：零样本克隆只需上传 3–10 秒干净人声并命名档案。
3. 输入一句话，点播放试听。首句会等待引擎冷启动，之后是秒级响应。

### 用一条命令

```bash
# 查看已有音色档案名
curl http://127.0.0.1:9881/api/adr/v1/profiles

# 用档案 demo 合成一段 wav
curl -X POST http://127.0.0.1:9881/api/adr/v1/tts \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"你好，这是 ADR 合成测试\", \"profile\": \"demo\", \"media_type\": \"wav\"}" \
  --output out.wav
```

把 `profile` 换成你自己的档案名即可。需要流式、OpenAI 兼容或 GSV 协议时，见 [tts-api-spec.md](tts-api-spec.md)。

## 6 接下来看什么

| 文档 | 内容 |
| --- | --- |
| [guide.md](guide.md) | 使用指南：控制台、设置、克隆与训练流程 |
| [troubleshooting.md](troubleshooting.md) | 启动失败、显存不足、合成异常、报错码排查 |
| [tts-api-spec.md](tts-api-spec.md) | 四套协议面、参数、错误码与差异清单 |
| [neko.md](neko.md) | 接入 N.E.K.O 的分步图解 |
| [device-requirements.md](device-requirements.md) | 设备与显存要求、各档位能力对照 |
