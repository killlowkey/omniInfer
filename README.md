# OmniInfer

把视觉检测、多模态复核、知识库检索、语言模型总结和业务回调串成一条可执行的流程。Rust 控制面托管中文控制台、调度节点并保存运行记录，Python Worker 运行模型和视频采样。

## 启动

安装 Docker 和 Compose v2 后，在仓库根目录运行对应系统的脚本。脚本首次启动会随机生成管理凭证和 Worker 凭证，后续启动沿用原值。

```powershell
.\deploy\install.ps1
```

```sh
sh deploy/install.sh
```

浏览器打开 http://127.0.0.1:8080 ，从 `deploy/.env` 取出 `OMNI_ADMIN_KEY` 登录。Compose 默认只绑定回环地址，数据保存在 Docker 卷。升级前备份数据卷和环境配置。不要把控制面或 Worker 直接暴露给公网。

## 本地开发

需要稳定版 Rust 和 C/C++ 工具链、uv、Python 3.12、Node.js 24 和 npm。在仓库根目录直接运行 Makefile 一键启动（自动按需安装依赖、构建界面和服务并拉起控制面与 Worker，按 Ctrl+C 停止）：

```sh
make
```

更多常用命令：

```sh
make run    # 一键启动生产控制台 (http://127.0.0.1:8080) 与 Worker (8090)
make dev    # 前端热更新开发模式 (Vite HMR http://127.0.0.1:5173 + 控制面 + Worker)
make check  # 全栈格式校验、Clippy、Ruff、Mypy、TypeScript 与单元测试
make smoke  # 跨服务离线端到端冒烟测试
make help   # 查看全部命令
```

也可直接运行 `python scripts/dev.py`。原生开发默认仅监听 127.0.0.1，控制面端口 8080、Worker 端口 8090，演示管理密钥为 `local-admin`（Windows 下会自动识别并优先使用 `stable-x86_64-pc-windows-msvc` 工具链以避免 GNU 冲突）。生产环境配置两个不同的长随机密钥 `OMNI_ADMIN_KEY` 和 `OMNI_WORKER_TOKEN`，后者在两端相同。服务端非回环监听时要求两项至少各 24 字符。

## 试跑

打开知识库，搜索“烟火”或“质检”。在编排页选择“企业知识问答”，输入问题并运行。视频页使用地址 `synthetic`，绑定 `detector` 和 `security`，启动后查看事件与执行轨迹。在开放平台创建通用 Webhook，订阅 `alert.confirmed`，观察签名回调和投递记录。

预置的 `demo`、`detector` 为离线演示，返回可预期结果。要做真实分析，先将权重挂到 Worker，在控制台配置算法和模型，再把流程里的节点切换为实际 ID。对话和向量请求由官方 Python SDK 发往配置的提供商。样例 SOP 只用于演示。

```sh
cargo run -p omni-cli -- health
cargo run -p omni-cli -- list nodes
cargo run -p omni-cli -- run qa 质检
```

## 工程验证

`just build` 构建发布版并同步依赖，`just check` 运行 Rust、Python 和 TypeScript 检查。执行以下命令做跨服务测试，脚本使用随机回环端口、临时数据库和本地回调接收器。测试前先构建界面并用 uv 同步 Worker。

```sh
cargo build --locked --workspace
python scripts/smoke.py
```

GitHub Actions 在分支推送与 PR 时执行质量检查和部署冒烟测试。推送 `v*` 标签会先跑 CI，再打包 Linux、Windows、macOS 二进制与控制台，构建 Worker Wheel，向 GHCR 发布 amd64 和 arm64 镜像，附带 SHA256SUMS 创建 GitHub Release。发布前同步 Cargo 和 Python 包版本，确认仓库允许 Actions 写入 Packages 与 Releases。二进制包从解压目录启动，另装 Worker Wheel 并运行 `omni-worker`，示例插件目录从源码复制。

## 使用与扩展

[架构与部署](docs/architecture.md) · [自定义算法](docs/custom-algorithms.md) · [知识库](docs/knowledge-base.md) · [开放 API 与 Webhook](docs/open-platform-and-webhooks.md) · [设备扩展](docs/extending-hardware.md) · [Worker 约定](python/omni-worker/README.md)

当前版本适用于单组织受信环境。SQLite 控制面运行单实例，应用按操作类型授权，未提供按知识库或模型隔离的多租户机制。接入生产数据前请配置 TLS、访问控制、出站网络限制、审计保留周期和备份策略。
