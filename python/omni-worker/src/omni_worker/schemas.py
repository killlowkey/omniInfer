from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ModelEngine = Literal[
    "openai",
    "anthropic",
    "vllm",
    "sglang",
    "ollama",
    "lmdeploy",
    "xinference",
    "mindie",
    "tensorrt_llm",
    "llama_cpp",
    "deepseek",
    "dashscope",
    "zhipu",
    "moonshot",
    "volcengine",
    "siliconflow",
    "spark",
    "local_vision",
    "mock",
    "onnx",
    "ultralytics",
    "tensorrt",
    "openvino",
    "pytorch",
    "opencv_dnn",
    "paddle",
    "ascend_cann",
    "rknn",
    "sophgo",
    "cambricon",
    "mindspore",
    "horizon_bpu",
    "musa",
    "metax",
    "hygon_dcu",
    "triton",
]


class Spec(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str
    path: str | None = None
    device: str | None = None
    labels: list[str] | None = None


class ModelSpec(Spec):
    engine: ModelEngine
    model: str | None = None
    base_url: str | None = None
    key_env: str | None = None
    disabled: bool = False


class AlgorithmSpec(Spec):
    engine: str
    plugin: str | None = None
    url: str | None = None
    threshold: float | None = Field(default=None, ge=0, le=1)
    iou_threshold: float | None = Field(default=None, ge=0, le=1)
    max_det: int | None = Field(default=None, ge=1, le=500)
    classes: list[str] | None = None
    roi: list[Any] | None = None
    precision: str | None = None
    batch_size: int | None = Field(default=None, ge=1, le=128)
    annotate: bool | None = None
    tracker: bool | None = None
    params: dict[str, Any] | None = None


class Chat(BaseModel):
    model: ModelSpec
    messages: list[dict[str, Any]]
    max_tokens: int = Field(gt=0)
    temperature: float | None = None
    stream: bool = False
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = None


class Embed(BaseModel):
    model: ModelSpec
    input: list[str]


class Infer(BaseModel):
    algorithm: AlgorithmSpec
    input: dict[str, Any]


class BatchInfer(BaseModel):
    algorithm: AlgorithmSpec
    inputs: list[dict[str, Any]]


class Crop(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    image: str
    box: tuple[float, float, float, float]
    pad_ratio: float = Field(default=0.0, ge=0.0, le=0.5)
    max_side: int = Field(default=384, ge=32, le=2048)


class CropBatch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    image: str
    boxes: list[tuple[float, float, float, float]] = Field(
        default_factory=list, max_length=64
    )
    pad_ratio: float = Field(default=0.15, ge=0.0, le=0.5)
    max_side: int = Field(default=384, ge=32, le=2048)


class VisionDescribe(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    image: str
    detections: list[dict[str, Any]] | None = None


AnalysisMode = Literal["small_only", "hybrid", "large_only"]


class EngineConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    engine: str = "onnx"
    weight: str | None = None
    path: str | None = None
    device: str | None = None
    precision: str | None = None
    url: str | None = None
    key_env: str | None = None
    threshold: float | None = Field(default=0.25, ge=0, le=1)
    iou_threshold: float | None = Field(default=None, ge=0, le=1)
    max_det: int | None = Field(default=None, ge=1, le=500)
    labels: list[str] | None = None


class StreamPluginMount(BaseModel):
    model_config = ConfigDict(extra="allow")
    plugin: str
    enabled: bool = True
    classes: list[str] | None = None
    threshold: float | None = Field(default=None, ge=0, le=1)
    params: dict[str, Any] | None = None


class VlmReviewConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str | None = None
    prompt: str | None = None
    trigger_strategy: Literal["always", "gray_zone", "by_label"] = "always"
    low_threshold: float = Field(default=0.35, ge=0, le=1)
    high_threshold: float = Field(default=0.80, ge=0, le=1)
    trigger_labels: list[str] = Field(default_factory=list)
    evidence_mode: Literal["full", "full_and_crops", "full_and_temporal", "all"] = (
        "full_and_crops"
    )
    max_crops: int = Field(default=3, ge=1, le=4)
    pad_ratio: float = Field(default=0.15, ge=0.0, le=0.5)
    decision_mode: Literal["vlm_veto", "vlm_enhance", "consensus"] = "vlm_veto"
    vlm_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    consensus_threshold: float = Field(default=0.6, ge=0.0, le=1.0)


class Stream(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str
    url: str
    fps: float = Field(gt=0, le=120)
    threshold: float = Field(ge=0, le=1)
    cooldown: float = Field(ge=0)
    diff: float | None = Field(None, ge=0)
    algorithm: AlgorithmSpec | None = None
    pipeline_id: str = ""
    analysis_mode: AnalysisMode | None = None
    engine_config: EngineConfig | None = None
    plugins: list[StreamPluginMount] | None = None
    vlm_review: VlmReviewConfig | None = None
    region: str | None = None
    tenant: str | None = None
    mode: str | None = None
    protocol: str | None = None
    device_id: str | None = None
    channel_id: str | None = None
    source_config: dict[str, Any] | None = None
    roi: list[Any] | None = None
    exclude_rois: list[Any] | None = None
    tripwire: dict[str, Any] | None = None
    schedule: list[dict[str, Any]] | None = None
    detect_mode: Literal["small_model", "zero_shot"] = "small_model"
    zero_shot_prompt: str | None = None
    min_dwell_sec: float = Field(default=0.0, ge=0.0)
    classes: list[str] | None = None
    annotate: bool = True


class OnvifDiscoverReq(BaseModel):
    timeout: float = Field(default=2.5, ge=0.3, le=10.0)


class OnvifProbeReq(BaseModel):
    endpoint: str
    username: str = ""
    password: str = ""
    timeout: float = Field(default=6.0, ge=1.0, le=30.0)


class OnvifPtzReq(BaseModel):
    endpoint: str
    ptz_url: str = ""
    profile_token: str
    action: str
    username: str = ""
    password: str = ""
    speed: float = Field(default=0.5, ge=0.05, le=1.0)
    preset_token: str | None = None


class Gb28181ConfigReq(BaseModel):
    enabled: bool = False
    sip_id: str = "34020000002000000001"
    sip_domain: str = "3402000000"
    listen_host: str = "0.0.0.0"
    listen_port: int = Field(default=5060, ge=0, le=65535)
    public_ip: str = ""
    password: str = ""
    rtp_port_start: int = Field(default=30000, ge=1024, le=65535)
    rtp_port_end: int = Field(default=30200, ge=1024, le=65535)
    media_server_rtsp_template: str = ""


class Gb28181CatalogReq(BaseModel):
    device_id: str


class Gb28181PtzReq(BaseModel):
    device_id: str
    channel_id: str = ""
    action: str
    speed: float = Field(default=0.5, ge=0.05, le=1.0)
    preset_num: int = Field(default=1, ge=1, le=255)


class StreamBatchStart(BaseModel):
    streams: list[Stream]


class StreamBatchStop(BaseModel):
    ids: list[str]


class StreamMuxItem(BaseModel):
    id: str
    max_width: int = Field(default=640, ge=0, le=3840)
    max_fps: float = Field(default=15.0, gt=0, le=60.0)
    quality: int = Field(default=72, ge=40, le=95)
    annotated: bool = False
    include_frames: bool = True


class StreamMuxReq(BaseModel):
    streams: list[StreamMuxItem] = Field(default_factory=list, max_length=64)


class PluginSource(BaseModel):
    code: str


class Detection(BaseModel):
    label: str
    score: float
    box: tuple[float, float, float, float]
    track_id: int | None = None
    dwell_sec: float | None = None
    plugin: str | None = None


class Result(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    detections: list[Detection]
    score: float
