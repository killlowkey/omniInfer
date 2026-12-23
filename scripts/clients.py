"""Exercise official client libraries against the gateway using its offline demo."""

import os

import anthropic
import openai


def verify(base: str, key: str) -> None:
    messages = [{"role": "user", "content": "演示任务"}]
    with anthropic.Anthropic(api_key=key, base_url=base, max_retries=0) as client:
        with client.messages.stream(
            model="demo", messages=messages, max_tokens=120, system="请用中文回答"
        ) as stream:
            text = "".join(stream.text_stream)
            assert "演示任务" in text
            assert stream.get_final_message().stop_reason == "end_turn"
        msg = client.messages.create(model="demo", messages=messages, max_tokens=120)
        assert msg.content[0].text.endswith("演示任务")

    with openai.OpenAI(api_key=key, base_url=base + "/v1", max_retries=0) as client:
        chunks = client.chat.completions.create(
            model="demo", messages=messages, stream=True
        )
        assert "演示任务" in "".join(
            chunk.choices[0].delta.content or "" for chunk in chunks
        )
        assert (
            client.chat.completions.create(model="demo", messages=messages)
            .choices[0]
            .message.content.endswith("演示任务")
        )
        assert (
            len(
                client.embeddings.create(model="demo", input=["测试"]).data[0].embedding
            )
            > 0
        )

    print("Official OpenAI and Anthropic clients passed")


if __name__ == "__main__":
    verify(
        os.getenv("OMNI_SERVER_URL", "http://127.0.0.1:8080"),
        os.getenv("OMNI_ADMIN_KEY", "local-admin"),
    )
