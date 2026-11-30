import os
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException

from .agent import respond
from .models import Chat, Match, Profile, Reply, Search
from .provider import Provider
from .search import rank
from .store import connect, initialize
from pathlib import Path

from fastapi.responses import FileResponse

def create_app(path=None, provider=None):
    path = path or os.getenv("COMPASS_DB", "data/compass.sqlite3")
    provider = provider or Provider()

    @asynccontextmanager
    async def lifespan(_):
        initialize(path)
        yield

    app = FastAPI(title="Job Compass", version="0.1.0", lifespan=lifespan)
    
    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(
            Path(__file__).with_name("web") / "index.html",
            media_type="text/html",
        )
    
    def get_profile(db, session_id):
        row = db.execute("SELECT profile FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Session not found")
        return Profile.model_validate_json(row["profile"])

    @app.get("/health")
    def health():
        with connect(path) as db:
            count = db.execute("SELECT count(*) FROM jobs").fetchone()[0]
        return {"status": "ok", "indexed_jobs": count}

    @app.post("/sessions", status_code=201)
    def new_session(profile: Profile):
        session_id = uuid4().hex
        with connect(path) as db:
            db.execute("INSERT INTO sessions VALUES (?, ?)", (session_id, profile.model_dump_json()))
        return {"session_id": session_id}

    @app.put("/sessions/{session_id}/profile")
    def update_profile(session_id: str, profile: Profile) -> Profile:
        with connect(path) as db:
            cursor = db.execute("UPDATE sessions SET profile=? WHERE id=?",
                                (profile.model_dump_json(), session_id))
            if not cursor.rowcount:
                raise HTTPException(404, "Session not found")
        return profile

    @app.post("/search")
    def search(request: Search, session_id: str | None = None) -> list[Match]:
        with connect(path) as db:
            profile = get_profile(db, session_id) if session_id else Profile()
        return rank(path, request, profile, provider)

    @app.post("/sessions/{session_id}/chat")
    def chat(session_id: str, request: Chat) -> Reply:
        with connect(path) as db:
            profile = get_profile(db, session_id)
            history = db.execute(
                "SELECT message, reply FROM turns WHERE session_id=? ORDER BY seq DESC LIMIT 4",
                (session_id,),
            ).fetchall()
        reply = respond(path, provider, profile, list(reversed(history)), request.message)
        with connect(path) as db:
            db.execute("INSERT INTO turns(session_id, message, reply) VALUES (?, ?, ?)",
                       (session_id, request.message, reply.answer))
        return reply

    return app


app = create_app()
