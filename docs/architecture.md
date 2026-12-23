# 系统架构与运行边界

```mermaid
flowchart LR
    A["控制台 / 第三方应用"] --> B["Axum 网关与鉴权"]
    B --> C["DAG 条件与编排"]
    B --> D["调度器"]
    C --> D
    D --> E["Python Worker 池"]
    E --> F["ONNX / YOLO / 插件 / HTTP"]
    E --> G["OpenAI 和 Anthropic SDK"]
    H["视频源"] --> E
    E -->|"心跳和命中事件"| B
    C --> K["混合检索"]
    K --> I["SQLite + FTS5"]
    C --> I
    C --> J["Webhook 队列"]
    J --> I
    J --> L["业务系统 / 机器人"]
```

控制面使用 `MetadataStore` 保存按类型和 ID 隔离的 JSON 配置、节点、任务、执行记录与投递记录。迁移在首次打开数据库时自动执行。知识库分块与 FTS5 更新在同一事务完成。向量检索实现单独的 `VectorStore`，可替换成外部服务。当前交付的存储后端为 SQLite。数据库默认路径为工作目录下的 `omni.sqlite`，可设 `OMNI_DB`。静态目录用 `OMNI_WEB` 指定，默认 `web/dist`。

每个 Worker 每 5 秒报告节点 ID、地址、设备、负载和可用插件。调度器过滤超过 20 秒的旧心跳，匹配设备种类、最低空闲内存、部署节点和插件，再按负载、内存排序。连接失败短暂避开故障节点。模型配置显式设置 `fallback_id` 后才会尝试备用模型，流开始后不会自动重放。跨域降级会把输入和检索资料发往备用服务，请先确认数据授权。

流程只接受一个输入根节点，保存时检查唯一 ID、引用和环。按拓扑顺序运行，共享本次执行的上下文。条件支持 `gte` 和 `eq`，未指定 `when` 的输出边默认走真分支。多路合并时任意上游激活即可进入，节点只运行一次。区域裁剪取首个检测框。VLM 复核要求返回含布尔型 confirmed 和字符串 description 的 JSON。模拟流和摄像头在 Worker 侧抽帧、帧差过滤、按阈值与冷却时间触发。已经检测过的同名算法不会重复推理。服务端保存轨迹和推送摘要时去掉顶层原图。

异步任务保存在本地，控制面重启后未完成任务标记为失败。Worker 重启后请在控制台停止并重新启动已有视频流。运行轨迹、事件、分块、回调地址与签名密钥持久化在本机，未自动清理。管理员应限制文件访问并定期归档。建议在小规模可信网络使用，审计 API 目前返回整个列表。

## 部署拓扑

首次执行安装脚本后，可在 deploy 目录启用第二个 Worker，或启用带 Ultralytics 依赖的 NVIDIA Worker。GPU 配置需要支持 gpus 的 Compose 版本、宿主机驱动与 NVIDIA Container Toolkit。TensorRT 需要另外安装与目标设备匹配的运行库。vLLM 使用外部已运行的兼容服务。

```sh
docker compose -f docker-compose.yml -f docker-compose.multi-node.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

跨主机运行 Worker 时设置唯一的 `OMNI_WORKER_ID`、可双向访问的 `OMNI_SERVER_URL` 和 `OMNI_WORKER_URL`，以及监听地址 `OMNI_WORKER_HOST`。仅开放给受信网段，使用加密隧道或 TLS 反代。Worker 凭证能注册调度目标，只发给受控节点。Kubernetes 示例见 [单副本示例](../deploy/k8s/omni.yaml)，替换两个镜像标签，创建包含两个密钥的 omni-keys Secret 并准备默认存储类。示例使用同一 Pod 中的两个容器。Kubernetes 原生调度器留作后续扩展。
