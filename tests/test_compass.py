import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from compass.api import create_app
from compass.models import Job, Profile, Search
from compass.provider import Provider
from compass.search import rank
from compass.store import import_snapshot, initialize

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "jobs.json"


class ScriptedProvider:
    key = "test"
    embedding_model = ""

    def __init__(self, cited_id="rag-intern"):
        self.cited_id = cited_id
        self.received_history = False

    def chat(self, messages, tool, schema=None):
        if schema:
            assert messages[-1]["role"] == "tool"
            return {"content": json.dumps({"answer": "This role builds PDF citations.",
                                           "job_ids": [self.cited_id]})}
        self.received_history = any(
            message["content"] == "Find document question answering and PDF citations"
            for message in messages
        )
        assert tool["function"]["name"] == "search_jobs"
        return {"content": None, "tool_calls": [
            {"id": "test-call", "type": "function", "function": {
                "name": "search_jobs", "arguments": '{"query":"PDF citations","mode":"remote"}'
            }}
        ]}


class VectorProvider:
    key = "test"
    embedding_model = "test-model"
    vector_key = "test-provider:test-model"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[1, 0] if ("Document AI" in text or text == "scholarly paraphrase") else [0, 1]
                for text in texts]


class CompassTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.sqlite3"
        self.jobs = TypeAdapter(list[Job]).validate_json(FIXTURE.read_text())
        self.offline = Provider()
        self.offline.key = None
        self.offline.embedding_model = ""
        initialize(self.path)
        import_snapshot(self.path, self.jobs, self.offline)

    def test_http_search_profile_and_memory_after_restart(self):
        with TestClient(create_app(self.path, self.offline)) as client:
            self.assertEqual(client.get("/health").json()["indexed_jobs"], 18)
            response = client.post("/sessions", json={"skills": ["Python", "OCR"]})
            self.assertEqual(response.status_code, 201)
            sid = response.json()["session_id"]
            url = f"/sessions/{sid}/chat"
            response = client.post(url, json={"message": "Find document question answering and PDF citations"})
            self.assertEqual(response.status_code, 200)
        with TestClient(create_app(self.path, self.offline)) as client:
            reply = client.post(url, json={"message": "What about remote?"}).json()
            self.assertEqual(reply["engine"], "offline")
            self.assertEqual(reply["matches"][0]["job"]["id"], "rag-intern")
            self.assertIn("OCR", reply["matches"][0]["matched_skills"])
            self.assertTrue(all(match["job"]["mode"] == "remote" for match in reply["matches"]))
            self.assertEqual(client.post("/sessions/missing/chat", json={"message": "Python"}).status_code, 404)

    def test_snapshot_updates_index_and_rejects_duplicates(self):
        updated = self.jobs[0].model_copy(update={"description": "Distinctive quokka context"})
        import_snapshot(self.path, [updated], self.offline)
        with self.assertRaises(ValueError):
            import_snapshot(self.path, [updated, updated], self.offline)
        with TestClient(create_app(self.path, self.offline)) as client:
            self.assertEqual(client.get("/health").json()["indexed_jobs"], 1)
            self.assertEqual(client.post("/search", json={"query": "quokka"}).json()[0]["job"]["id"],
                             updated.id)
            self.assertEqual(client.post("/search", json={"query": "OCR"}).json(), [])

    def test_personalization_changes_order(self):
        neutral = rank(self.path, Search(query="Python"), Profile(), self.offline)
        profile = Profile(skills=["Python", "Embeddings", "OCR", "LLMs"])
        personal = rank(self.path, Search(query="Python"), profile, self.offline)
        self.assertNotEqual(neutral[0].job.id, personal[0].job.id)
        self.assertEqual(personal[0].job.id, "rag-intern")

    def test_llm_tools_citations_and_invalid_id_fallback(self):
        with TestClient(create_app(self.path, self.offline)) as client:
            sid = client.post("/sessions", json={}).json()["session_id"]
            url = f"/sessions/{sid}/chat"
            client.post(url, json={"message": "Find document question answering and PDF citations"})
        provider = ScriptedProvider()
        with TestClient(create_app(self.path, provider)) as client:
            reply = client.post(url, json={"message": "What about remote?"}).json()
            self.assertEqual(reply["engine"], "llm")
            self.assertTrue(provider.received_history)
            self.assertEqual([match["job"]["id"] for match in reply["matches"]], ["rag-intern"])
        with TestClient(create_app(self.path, ScriptedProvider("invented"))) as client:
            reply = client.post(url, json={"message": "What about remote?"}).json()
            self.assertEqual(reply["engine"], "fallback")
            self.assertEqual(reply["matches"][0]["job"]["id"], "rag-intern")

    def test_semantic_candidate_and_vector_cache(self):
        provider = VectorProvider()
        import_snapshot(self.path, self.jobs, provider)
        import_snapshot(self.path, self.jobs, provider)
        self.assertEqual(len(provider.calls), 1)
        changed = self.jobs[0].model_copy(update={"description": "Updated listing"})
        import_snapshot(self.path, [changed, *self.jobs[1:]], provider)
        self.assertEqual(len(provider.calls[1]), 1)
        matches = rank(self.path, Search(query="scholarly paraphrase"), Profile(), provider)
        self.assertEqual([match.job.id for match in matches], ["rag-intern"])


if __name__ == "__main__":
    unittest.main()
