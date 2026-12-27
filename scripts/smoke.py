"""Offline test. All data lives in a disposable DB and all traffic stays on loopback."""

import hashlib
import hmac
import json
import os
import secrets
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dev import ROOT, WORKER, services

secret = secrets.token_hex(24)
received = []


class Sink(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/detect":
            result = {
                "score": 0.98,
                "detections": [
                    {"label": "person", "score": 0.98, "box": [0, 0, 40, 40]}
                ],
            }
        else:
            expected = (
                "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            )
            assert hmac.compare_digest(self.headers["X-Omni-Signature"], expected)
            received.append(json.loads(body))
            result = {"ok": True}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())


def address():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()


def wait(check, seconds=120):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except HTTPError:
            raise
        except OSError:
            pass
        time.sleep(0.25)
    raise TimeoutError(check)


def run(env, sink, children):
    base = env["OMNI_SERVER_URL"]
    admin = None
    prefix = "/api/v1/"

    def call(path, data=None, key=None, stream=False):
        if key is None:
            key = admin
        headers = {"Content-Type": "application/json"}
        if path == "/v1/messages":
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        elif key is not None:
            headers.update({"Authorization": "Bearer " + key})
        req = Request(
            base + path,
            data=None if data is None else json.dumps(data).encode(),
            headers=headers,
        )
        try:
            resp = urlopen(req, timeout=25)
        except HTTPError as err:
            print(path, err.code, err.read())
            raise
        if stream:
            return resp
        with resp:
            return json.load(resp)

    wait(lambda: call("/health"))
    admin = call(
        prefix + "auth/login",
        {"username": env["OMNI_ADMIN_USER"], "password": env["OMNI_ADMIN_PASSWORD"]},
    )["token"]
    # Background alert enrichment selects its own model independently of the
    # pipeline. Keep it offline so pending network calls cannot delay restart.
    for model in call(prefix + "models"):
        if model["engine"] not in ("mock", "local_vision"):
            call(prefix + f"models/{model['id']}/status", {"disabled": True})
    wait(
        lambda: (
            call(prefix + "nodes")
            and "intrusion" in call(prefix + "nodes")[0]["plugins"]
        )
    )
    if (ROOT / "web/dist/index.html").exists():
        with urlopen(base + "/") as r:
            assert b"<html" in r.read()
    assert call("/openapi.json")["openapi"] == "3.1.0"
    print("healthy server, worker and plugin")
    hook = call(
        prefix + "webhooks",
        {
            "name": "sink",
            "url": sink + "/push",
            "events": ["alert.confirmed"],
            "format": "json",
            "secret": secret,
        },
    )
    app = call(
        prefix + "apps",
        {
            "name": "CI",
            "scopes": ["chat", "embed", "kb", "jobs"],
            "callback_id": hook["id"],
            "qps": 100,
        },
    )
    key = app["key"]
    assert "key" not in call(prefix + "apps")[0]
    try:
        call(prefix + "nodes", key=key)
        raise AssertionError("scope bypass")
    except HTTPError as e:
        assert e.code == 401
    body = {
        "model": "demo",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    assert (
        "Hello"
        in call("/v1/chat/completions", body, key)["choices"][0]["message"]["content"]
    )
    assert "Hello" in call("/v1/messages", body, key)["content"][0]["text"]
    for route in ("/v1/messages", "/v1/chat/completions"):
        with call(route, dict(body, stream=True), key, True) as stream:
            data = stream.read().decode()
            if route.endswith("messages"):
                events = [
                    line.split(": ")[1]
                    for line in data.splitlines()
                    if line.startswith("event: ")
                ]
                assert events[:2] == ["message_start", "content_block_start"]
                assert "content_block_delta" in events
                assert events[-3:] == [
                    "content_block_stop",
                    "message_delta",
                    "message_stop",
                ]
            else:
                assert "[DONE]" in data and "chat.completion.chunk" in data
    assert call("/v1/embeddings", {"model": "demo", "input": ["abc"]}, key)["data"][0][
        "embedding"
    ]
    print("OpenAI + Anthropic, SSE, embeddings and scopes passed")
    if env.get("OMNI_TEST_CLIENTS"):
        subprocess.run(
            [children[1].args[0], str(ROOT / "scripts/clients.py")],
            env=dict(env, OMNI_ADMIN_KEY=key),
            check=True,
            timeout=240,
        )
    kb = call(prefix + "knowledge-bases", {"name": "test", "embedding_model": "demo"})[
        "id"
    ]
    kb_path = prefix + "knowledge-bases/" + kb
    call(kb_path + "/documents", {"title": "SOP", "content": "阀门检查编号 ZB771"})
    query = {"query": "阀门"}
    assert call("/open/v1/kb/" + kb + "/search", query, key)[0]["title"] == "SOP"
    answer = call(kb_path + "/ask", query)
    assert "ZB771" in answer["answer"] and answer["citations"]
    qa_p = next(p for p in call(prefix + "pipelines") if p["id"] == "qa")
    qa_p["id"] = "smoke-qa"
    for node in qa_p["nodes"]:
        if node["type"] in ("vlm_analyze", "llm_reason"):
            node["model"] = "demo"
    call(prefix + "pipelines", qa_p)
    job = call(
        "/open/v1/jobs", {"pipeline_id": "smoke-qa", "input": {"query": "烟火"}}, key
    )
    wait(lambda: call("/open/v1/jobs/" + job["id"], key=key)["status"] == "completed")
    wait(lambda: any(e["event"] == "job.completed" for e in received))
    print("RAG, async job and callback passed")
    alg = call(
        prefix + "algorithms",
        {"engine": "http", "name": "test", "url": sink + "/detect"},
    )
    p = next(p for p in call(prefix + "pipelines") if p["id"] == "security")
    p["id"] = "smoke"
    p["nodes"][1]["algorithm_id"] = alg["id"]
    for node in p["nodes"]:
        if node["type"] in ("vlm_analyze", "llm_reason"):
            node["model"] = "demo"
    p["nodes"].append({"type": "webhook_push", "id": "sink", "webhook_id": hook["id"]})
    p["edges"].append({"source": "7", "target": "sink"})
    call(prefix + "pipelines", p)
    src = call(
        prefix + "streams",
        {
            "name": "synthetic",
            "pipeline_id": "smoke",
            "url": "synthetic",
            "algorithm_id": alg["id"],
            "cooldown": 60,
        },
    )
    endpoint = prefix + "streams/" + src["id"]
    with call(prefix + "events/stream", stream=True) as events:
        call(endpoint + "/start", {})
        line = next(line for line in events if line.startswith(b"data:"))
        assert json.loads(line[5:])["event"] == "stream.triggered"
        wait(
            lambda: {"pipeline.push", "alert.confirmed"}.issubset(
                {e["event"] for e in received}
            )
        )
        if env.get("OMNI_TEST_RESTART"):
            worker = children[1]
            worker.terminate()
            worker.wait(timeout=12)
            children[1] = subprocess.Popen(worker.args, cwd=WORKER, env=env)
            wait(lambda: sum(e["event"] == "alert.confirmed" for e in received) >= 2)
            print("worker restart resumed sampling")
        call(endpoint + "/stop", {})
    result = next(e["data"] for e in received if e["event"] == "alert.confirmed")
    assert result["confirmed"] and result["citations"] and result["answer"]
    assert len(result["trace"]) == 9
    wait(
        lambda: (
            len([d for d in call(prefix + "deliveries") if d["status"] == "delivered"])
            >= 3
        )
    )
    print(
        "synthetic stream, custom detector, ROI, VLM, SOP, LLM, signed hooks and audit passed"
    )


if __name__ == "__main__":
    with (
        ThreadingHTTPServer(address(), Sink) as sink,
        tempfile.TemporaryDirectory() as tmp,
    ):
        threading.Thread(target=sink.serve_forever, daemon=True).start()
        try:
            bind = "{}:{}".format(*address())
            worker = address()[1]
            env = dict(
                os.environ,
                OMNI_BIND=bind,
                OMNI_SERVER_URL="http://" + bind,
                OMNI_WORKER_PORT=str(worker),
                OMNI_WORKER_HOST="127.0.0.1",
                OMNI_WORKER_URL=f"http://127.0.0.1:{worker}",
                OMNI_DB=str(Path(tmp) / "smoke.sqlite"),
                OMNI_ADMIN_USER="admin",
                OMNI_ADMIN_PASSWORD=secrets.token_hex(24),
                OMNI_WORKER_TOKEN=secrets.token_hex(24),
                OMNI_ALLOW_PLUGIN_EDIT="1",
                OMNI_ALLOW_PRIVATE_URLS="1",
            )
            with services(env) as processes:
                run(env, "http://{}:{}".format(*sink.server_address), processes)
        finally:
            sink.shutdown()
