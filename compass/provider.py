import os

import httpx


class Provider:
    def __init__(self):
        self.key = os.getenv("OPENAI_API_KEY")
        self.base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.chat_model = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "")

    @property
    def vector_key(self):
        return f"{self.base}:{self.embedding_model}"

    def post(self, path, payload):
        read_timeout = 45.0 if path == "chat/completions" else 12.0
        timeout = httpx.Timeout(12.0, read=read_timeout)
        with httpx.Client(timeout=timeout, transport=httpx.HTTPTransport(retries=1)) as client:
            response = client.post(
                f"{self.base}/{path}", json=payload,
                headers={"Authorization": f"Bearer {self.key}"},
            )
            response.raise_for_status()
            return response.json()

    def embed(self, texts):
        rows = self.post(
            "embeddings", {"model": self.embedding_model, "input": texts}
        )["data"]
        indexed = [
            (row.get("index", position), row["embedding"])
            for position, row in enumerate(rows)
        ]
        ordered = sorted(indexed, key=lambda item: item[0])
        if [index for index, _ in ordered] != list(range(len(texts))):
            raise ValueError("Embedding response did not contain one vector per input")
        return [embedding for _, embedding in ordered]

    def chat(self, messages, tool, schema=None):
        payload = {"model": self.chat_model, "messages": messages, "max_completion_tokens": 800}
        if schema is None:
            payload.update(tools=[tool], parallel_tool_calls=False)
        else:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "job_answer", "strict": True, "schema": schema},
            }
        return self.post("chat/completions", payload)["choices"][0]["message"]
