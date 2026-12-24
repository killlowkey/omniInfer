# OmniInfer

工业级多模态与异构算力统一推理平台：打通国际与国产全栈推理引擎，将高速视觉小模型、多目标追踪、多模态大模型二次复核（VLM）、混合知识库检索（RAG）、大语言模型研判与业务回调编排成完整闭环；Rust 控制面基于 64 分片无锁索引与一致性哈希环支撑 **10 万+ 并发视频流集群调度**，Python Worker 负责异构引擎执行、动态批处理、自定义插件热加载与实时流推理。

## 核心特性

- **全栈推理引擎矩阵（国际 + 国产算力）**
  - 通用视觉引擎：ONNX Runtime（CPU / CUDA / TensorRT / DirectML / OpenVINO / CANN EP）、Ultralytics YOLO、NVIDIA TensorRT、Intel OpenVINO、OpenCV DNN、PyTorch / TorchScript、Triton Inference Server
  - 国产算力引擎：华为昇腾 CANN（`.om` / ACL）、华为昇思 MindSpore Lite、百度飞桨 PaddleInference、瑞芯微 RKNN（RK3588 / RK3576）、算能 Sophgo SAIL（BM1684X）、寒武纪 MagicMind、地平线 Horizon BPU、摩尔线程 MUSA、沐曦 MetaX MACA、海光 DCU（无卡开发机自动启用 ONNX 兼容验证通道，零改动切换真机 NPU）
  - 大模型与多模态引擎：华为昇腾 MindIE、DeepSeek、通义千问 DashScope（Qwen-VL）、智谱 GLM-4V、火山豆包方舟、月之暗面 Kimi、硅基流动、讯飞星火、LMDeploy、Xinference、vLLM、SGLang、Ollama、TensorRT-LLM、llama.cpp、OpenAI、Anthropic，以及开箱即用的**内置离线视觉复核大模型**（无需外部 API Key，直接联动本地 YOLO ONNX 与 OpenCV 场景特征完成真实复核）
- **工业级大小模型联动与自定义算法**
  - 内置 5 款工业自定义算法插件：区域入侵（`intrusion`）、安全帽劳保合规（`ppe_safety`）、烟火融合检测（`fire_smoke`）、智慧交通车流统计（`traffic_count`）、工业产线表面缺陷检测（`defect_inspect`）
  - 控制台内置自定义 Python 插件工作台：支持在线编辑代码、AST 安全校验、零停机热重载与真实素材一键试跑
  - 支持 IoU 多目标追踪（持久化 `track_id` 与停留时长）、多边形 ROI 过滤、动态 Micro-Batching 与实时标注画布渲染
- **异构集群与 10 万+ 并发视频流调度**
  - 控制面采用 64 分片 `ShardedStreamRegistry` + SplitMix64 FNV-1a 加权一致性哈希环，实测 100,000 路并发流注册、路由、检索分页与单节点故障漂移重平衡均在毫秒至百毫秒级完成
  - Worker 采用双层调度架构：实时媒体层（RTSP / GB28181 / MP4 / 样本流实时解码标注）+ 高密度时间轮多路复用层（单 Worker 轻量承载 10,000+ 路，集群弹性水平扩展突破 100,000+ 路）
  - 提供标准 Prometheus `/metrics` 指标接口、Docker Compose 多节点编排与 Kubernetes HPA 弹性扩缩清单
- **开箱即用真实素材与极简交互**
  - 内置真实开源监控、工业作业区、产线瓶装与城市交通图片及视频样本（`web/public/samples/`）
  - 简洁直观的苹果风格中控台：3 秒一键体验大小模型视觉联动、自定义插件热调试与 10 万路集群压测

## 快速启动

### 1. 本地开发一键启动

需要 Rust（stable）、Python 3.12 + `uv`、Node.js 24 + `npm`。

```sh
# 可选：首次拉取开源 YOLO ONNX 权重（yolov8n.onnx / yolo11s.onnx）
python scripts/download_assets.py

# 一键构建前端与 Rust 控制面，并同时拉起控制面 (:8080) 与 Worker (:8090)
make run
```

打开浏览器访问 `http://127.0.0.1:8080`（本机回环默认管理密钥 `local-admin`）。

### 2. Docker / 多节点集群 / Kubernetes 部署

```sh
# 单机 Docker Compose
sh deploy/install.sh        # Linux / macOS
.\deploy\install.ps1        # Windows

# 多节点异构集群（昇腾 + GPU + 边缘节点）
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.multi-node.yml up -d

# Kubernetes + HPA 弹性扩缩（支持 4~64 Worker 池）
kubectl apply -f deploy/k8s/omni.yaml
```

## 常用开发与验证命令

```sh
make run    # 一键启动控制面 (8080) 与 Worker (8090)
make dev    # Vite HMR 前端开发模式 (5173) + 控制面 + Worker
make check  # 全栈格式、Clippy (-D warnings)、Ruff、Mypy、TypeScript 与全量单元测试
make smoke  # 跨服务离线端到端冒烟测试
python scripts/bench_100k.py  # 10万路并发流调度、国产引擎与大小模型联动压测验证
```

## 架构目录

- `crates/omni-hal` — 国际与国产异构算力探测（CUDA / 昇腾 / RKNN / 算能 / 寒武纪 / 海光 / 摩尔线程 / 沐曦 / 地平线 / 昆仑芯）与全栈引擎目录
- `crates/omni-scheduler` — 64 分片并发流注册表与加权一致性哈希集群调度器
- `crates/omni-orchestrator` — 可视化 DAG 流程编排引擎（含安防、劳保、质检、交通、问答 5 大工业模板）
- `crates/omni-gateway` — 统一 OpenAI / Anthropic / OpenAPI 网关、集群控制面、自定义插件代理与 Prometheus `/metrics`
- `crates/omni-kb` & `crates/omni-webhook` — 混合向量+FTS5 知识库检索与带签名重试的飞书/钉钉/企微回调投递
- `python/omni-worker` — 多引擎推理 Worker（ONNX / YOLO / OpenCV DNN / 国产引擎适配 / 全量 LLM SDK / 5 款工业插件 / 双层高密度流调度器）
- `web/` — React 19 + TypeScript + Vite 极简工业级中控台（含真实样本素材 `web/public/samples/`）
