from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Spec(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    name: str
    path: str | None = None
    device: str | None = None
    labels: list[str] | None = None


class ModelSpec(Spec):
    engine: Literal["openai", "anthropic", "vllm", "mock", "onnx", "ultralytics"]
    model: str | None = None
    base_url: str | None = None
    key_env: str | None = None


class AlgorithmSpec(Spec):
    engine: str
    plugin: str | None = None
    url: str | None = None
    threshold: float | None = Field(None, ge=0, le=1)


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


class Detection(BaseModel):
    label: str
    score: float
    box: tuple[float, float, float, float]


class Result(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    detections: list[Detection]
    score: float
