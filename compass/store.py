import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from .models import Job
from .provider import Provider

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, payload TEXT NOT NULL, city TEXT NOT NULL,
    mode TEXT NOT NULL, kind TEXT NOT NULL, vector TEXT, vector_key TEXT
);
CREATE INDEX IF NOT EXISTS job_filters ON jobs(mode, kind, city);
CREATE VIRTUAL TABLE IF NOT EXISTS job_text USING fts5(id UNINDEXED, text);
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, profile TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS turns (
    seq INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    message TEXT NOT NULL, reply TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS session_turns ON turns(session_id, seq);
"""


@contextmanager
def connect(path):
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        yield db


def initialize(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as db:
        db.executescript(SCHEMA)


def import_snapshot(path, jobs: list[Job], provider: Provider):
    if len({job.id for job in jobs}) != len(jobs):
        raise ValueError("Duplicate job IDs in snapshot")
    documents = [
        f"{job.title} {job.title} {job.description} {' '.join(job.skills)}" for job in jobs
    ]
    vectors = [None] * len(jobs)
    if provider.embedding_model and jobs:
        if not provider.key:
            raise ValueError("Set OPENAI_API_KEY to index embeddings")
        with connect(path) as db:
            cached = {
                row["id"]: (row["payload"], row["vector"])
                for row in db.execute("SELECT id, payload, vector FROM jobs WHERE vector_key=?",
                                      (provider.vector_key,))
            }
        pending = []
        for index, job in enumerate(jobs):
            payload, vector = cached.get(job.id, (None, None))
            if payload == job.model_dump_json() and vector:
                vectors[index] = json.loads(vector)
            else:
                pending.append(index)
        for start in range(0, len(pending), 64):
            batch = pending[start:start + 64]
            for index, vector in zip(batch, provider.embed([documents[i] for i in batch]), strict=True):
                vectors[index] = vector
    with connect(path) as db:
        db.execute("DELETE FROM jobs")
        db.execute("DELETE FROM job_text")
        db.executemany("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?)", [
            (job.id, job.model_dump_json(), job.city.casefold(), job.mode, job.kind,
             json.dumps(vector) if vector is not None else None,
             provider.vector_key if vector is not None else None)
            for job, vector in zip(jobs, vectors, strict=True)
        ])
        db.executemany("INSERT INTO job_text VALUES (?, ?)", [
            (job.id, document) for job, document in zip(jobs, documents, strict=True)
        ])
