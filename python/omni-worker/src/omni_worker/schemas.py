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
    image: str
    box: tuple[float, float, float, float]


class Stream(BaseModel):
    id: str
    name: str
    url: str
    fps: float = Field(gt=0, le=120)
    threshold: float = Field(ge=0, le=1)
    cooldown: float = Field(ge=0)
    diff: float | None = Field(None, ge=0)
    algorithm: AlgorithmSpec
    pipeline_id: str
    region: str | None = None
    tenant: str | None = None
    mode: str | None = None
    roi: list[Any] | None = None
    classes: list[str] | None = None
    annotate: bool = True


class StreamBatchStart(BaseModel):
    streams: list[Stream]


class StreamBatchStop(BaseModel):
    ids: list[str]


class PluginSource(BaseModel):
    code: str


class Detection(BaseModel):
    label: str
    score: float
    box: tuple[float, float, float, float]
    track_id: int | None = None
    dwell_sec: float | None = None


class Result(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    detections: list[Detection]
    score: float
