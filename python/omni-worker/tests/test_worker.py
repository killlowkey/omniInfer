import json
import threading

import httpx
import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto as T
from onnx import helper as h

import omni_worker.app as worker
from omni_worker.engines import decode, encode
from omni_worker.schemas import Stream
from omni_worker.streams import Sampler

MOCK = {"id": "demo", "name": "Demo", "engine": "mock"}
STREAM = {
    "id": "camera",
    "name": "Cam",
    "url": "synthetic",
    "fps": 30,
    "threshold": 0.8,
    "cooldown": 30,
    "algorithm": MOCK,
    "pipeline_id": "pipe",
}


@pytest.fixture
def client(monkeypatch):
    messages = []
    event = threading.Event()

    async def capture(path, payload):
        messages.append((path, payload))
        if path == "/internal/trigger":
            event.set()

    monkeypatch.setattr(worker, "send", capture)
    monkeypatch.setattr(worker.hal, "devices", worker.hal.cpu)
    monkeypatch.setenv("OMNI_WORKER_TOKEN", "secret")
    with TestClient(worker.app) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/reload").status_code == 401
        c.headers["Authorization"] = "Bearer secret"
        c.messages = messages
        c.event = event
        yield c


def test_mock(client):
    body = {
        "model": MOCK,
        "max_tokens": 40,
        "messages": [{"role": "user", "content": "confirmed?"}],
    }
    assert json.loads(client.post("/chat", json=body).json()["text"])["confirmed"]
    body["messages"][0]["content"] = "KB: sample"
    chunks = client.post("/chat", json={**body, "stream": True}).text.splitlines()
    assert "KB: sample" in "".join(json.loads(c)["text"] for c in chunks)
    assert (
        len(
            client.post("/embed", json={"model": MOCK, "input": ["hello"]}).json()[
                "vectors"
            ][0]
        )
        == 256
    )


def test_stream_crop_plugin(client):
    assert client.post("/streams/start", json=STREAM).is_success
    assert client.event.wait(4)
    snap = client.get("/streams/camera/snapshot")
    assert snap.status_code == 200
    snap_data = snap.json()
    assert snap_data["image"] and snap_data["frames_sampled"] >= 1
    assert client.post("/streams/stop", json={"id": "camera"}).is_success
    assert client.get("/streams/camera/snapshot").status_code == 404
    data = dict(client.messages)
    assert data["/internal/heartbeat"]["devices"][0]["kind"] == "cpu"
    event = data["/internal/trigger"]
    assert event["pipeline_id"] == "pipe" and event["stream_id"] == "camera"
    image = event["input"]["image"]
    result = client.post("/crop", json={"image": image, "box": [0, 0, 50, 80]})
    assert decode(result.json()["image"]).shape[:2] == (80, 50)
    assert "intrusion" in client.post("/reload", json={}).json()["plugins"]
    plugin = {**MOCK, "engine": "plugin", "plugin": "intrusion"}
    assert client.post(
        "/infer", json={"input": event["input"], "algorithm": plugin}
    ).json()["intrusion"]
    sampler = Sampler(Stream(**STREAM, diff=1))
    assert sampler.read() and sampler.read() is None


def test_http(client, monkeypatch):
    def remote(url, json, headers, timeout):
        assert json == {"data": 1}
        return httpx.Response(
            200,
            json={"detections": [], "score": 0.6},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", remote)
    spec = {**MOCK, "engine": "http", "url": "http://remote/infer"}
    body = {"algorithm": spec, "input": {"data": 1}}
    assert client.post("/infer", json=body).json()["score"] == 0.6
    spec["url"] = "http://user:pass@remote/infer"
    result = client.post("/infer", json=body)
    assert result.status_code == 502 and "pass" not in result.text


def test_onnx(client, tmp_path):
    path = tmp_path / "fixture.onnx"
    output = h.make_tensor("boxes", T.FLOAT, [1, 6], [1, 2, 4, 6, 0.9, 0])
    node = h.make_node("Constant", [], ["out"], value=output)
    graph = h.make_graph(
        [node],
        "fixture",
        [h.make_tensor_value_info("image", T.FLOAT, [1, 3, 8, 8])],
        [h.make_tensor_value_info("out", T.FLOAT, [1, 6])],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    spec = {**MOCK, "engine": "onnx", "path": str(path), "labels": ["person"]}
    image = encode(np.zeros((16, 16, 3), np.uint8))
    assert client.post("/load", json={"model": spec}).is_success
    result = client.post(
        "/infer", json={"algorithm": spec, "input": {"image": image}}
    ).json()
    assert result["detections"][0]["box"] == [2, 4, 8, 12]
    assert result["detections"][0]["label"] == "person"
    assert client.post("/unload", json={"model": spec}).is_success
    assert not worker.app.state.registry.cache


def test_onnx_yolo_format_and_weight_upload(client, tmp_path, monkeypatch):
    monkeypatch.setenv("OMNI_WEIGHTS_DIR", str(tmp_path))
    # Build a synthetic YOLOv8/11-shaped ONNX model: input [1, 3, 16, 16], output [1, 6, 10]
    # 2 classes (4 box coords + 2 class scores), 10 candidate boxes (2 overlapping -> NMS keeps best)
    arr = np.zeros((6, 10), dtype=np.float32)
    arr[:, 0] = [8.0, 8.0, 8.0, 4.0, 0.92, 0.05]
    arr[:, 1] = [8.2, 8.2, 8.0, 4.0, 0.70, 0.02]
    output = h.make_tensor("out_t", T.FLOAT, [1, 6, 10], arr.flatten().tolist())
    node = h.make_node("Constant", [], ["output0"], value=output)
    graph = h.make_graph(
        [node],
        "yolo_fixture",
        [h.make_tensor_value_info("images", T.FLOAT, [1, 3, 16, 16])],
        [h.make_tensor_value_info("output0", T.FLOAT, [1, 6, 10])],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    meta = model.metadata_props.add()
    meta.key = "names"
    meta.value = "{0: 'person', 1: 'car'}"
    onnx.checker.check_model(model)
    raw_bytes = model.SerializeToString()

    # Upload weight file via worker endpoint
    bad = client.post(
        "/weights",
        params={"name": "bad.txt"},
        content=b"nope",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert bad.status_code == 400

    up = client.post(
        "/weights",
        params={"name": "yolo_demo.onnx"},
        content=raw_bytes,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert up.status_code == 200
    up_data = up.json()
    assert up_data["path"] == "weights/yolo_demo.onnx"
    assert up_data["labels"] == ["person", "car"]

    listed = client.get("/weights").json()["weights"]
    assert any(w["name"] == "yolo_demo.onnx" for w in listed)

    # Non-square 32x16 image -> letterbox scale=0.5, pad_x=0, pad_y=4
    spec = {
        **MOCK,
        "id": "yolo_demo",
        "engine": "onnx",
        "path": "weights/yolo_demo.onnx",
        "threshold": 0.5,
    }
    image = encode(np.zeros((16, 32, 3), np.uint8))
    res = client.post(
        "/infer", json={"algorithm": spec, "input": {"image": image}}
    ).json()
    assert len(res["detections"]) == 1
    det = res["detections"][0]
    assert det["label"] == "person"
    assert det["score"] == pytest.approx(0.92, abs=1e-3)
    # cx=8, cy=8, w=8, h=4 in 16x16 letterbox -> [4,6,12,10] -> undo pad_y=4, scale=0.5 -> [8,4,24,12]
    assert det["box"] == pytest.approx([8.0, 4.0, 24.0, 12.0], abs=0.2)

    assert client.delete("/weights/yolo_demo.onnx").status_code == 200
    assert client.get("/weights").json()["weights"] == []
