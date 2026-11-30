import json
import math
import re

import httpx

from .models import Job, Match, Profile, Search
from .store import connect

STOPWORDS = set("a an and are best can find for i in is job jobs looking me my of only or please "
                "role roles show suitable the to want what which with would".split())


def cosine(left, right):
    if len(left) != len(right):
        return 0
    denominator = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right)) / denominator if denominator else 0


def rank(path, request: Search, profile: Profile, provider, *, personalized=True):
    filters = {
        "city": request.city or profile.city,
        "mode": request.mode or profile.mode,
        "kind": request.kind or profile.kind,
    }
    clauses = [f"j.{key}=?" for key, value in filters.items() if value]
    params = [value.casefold() for value in filters.values() if value]
    where = " AND ".join(clauses) or "1=1"
    words = dict.fromkeys(re.findall(r"[^\W_]+", request.query.casefold()))
    expression = " OR ".join(f'"{word}"' for word in words if word not in STOPWORDS)
    query_vector = None
    if provider.key and provider.embedding_model:
        try:
            query_vector = provider.embed([request.query])[0]
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
            # Keep lexical search available during embedding-provider failures.
            pass
    with connect(path) as db:
        db.execute("BEGIN")
        lexical = []
        if expression:
            lexical = db.execute(
                f"SELECT j.payload FROM job_text JOIN jobs j ON j.id=job_text.id "
                f"WHERE job_text MATCH ? AND {where} ORDER BY bm25(job_text), j.id LIMIT 50",
                [expression, *params],
            ).fetchall()
        semantic = []
        if query_vector is not None:
            rows = db.execute(
                f"SELECT j.id, j.payload, j.vector FROM jobs j WHERE {where} AND j.vector_key=?",
                [*params, provider.vector_key],
            )
            scored = [(cosine(query_vector, json.loads(row["vector"])), row["id"], row["payload"])
                      for row in rows]
            semantic = [{"payload": payload} for score, _, payload in
                        sorted(scored, key=lambda row: (-row[0], row[1]))[:50] if score > 0.25]
        # A request with no domain terms can still browse eligible jobs.
        if not expression and not semantic:
            lexical = db.execute(
                f"SELECT j.payload FROM jobs j WHERE {where} ORDER BY j.id LIMIT 50", params
            ).fetchall()
    jobs = {}
    relevance = {}
    for rows in (lexical, semantic):
        for position, row in enumerate(rows):
            job = Job.model_validate_json(row["payload"])
            jobs[job.id] = job
            relevance[job.id] = relevance.get(job.id, 0) + 1 / (10 + position)
    skills = {skill.casefold() for skill in profile.skills}
    matches = []
    for job in jobs.values():
        matched = [skill for skill in job.skills if skill.casefold() in skills]
        missing = [skill for skill in job.skills if skill.casefold() not in skills]
        skill_bonus = 0.08 * len(matched) / max(1, len(job.skills)) if personalized else 0
        matches.append(Match(job=job, matched_skills=matched, skills_to_review=missing,
                             score=round(relevance[job.id] + skill_bonus, 6)))
    return sorted(matches, key=lambda match: (-match.score, match.job.id))[:request.limit]
