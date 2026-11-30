import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from .agent import respond
from .models import Job, Profile, Search
from .provider import Provider
from .search import rank
from .store import import_snapshot, initialize

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def evaluate(path, provider):
    metrics = []
    for case in json.loads((FIXTURES / "queries.json").read_text()):
        relevant = set(case.pop("relevant"))
        request = Search(**case)
        hits = [match.job.id in relevant for match in rank(path, request, Profile(), provider)]
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), request.limit)))
        metrics.append((
            sum(hits) / len(relevant),
            next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0),
            sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal,
        ))
    return dict(zip(("recall@5", "mrr@5", "ndcg@5"),
                    (round(sum(values) / len(values), 4) for values in zip(*metrics)), strict=True))


def agent_cases(path, provider):
    cases = [
        ("remote", Profile(mode="remote"), [], "Find LLM tool use roles", {"agent-remote", "eval-intern"}),
        ("followup", Profile(), [{"message": "Find document question answering and PDF citations",
                                   "reply": "I found a document AI role."}],
         "What about remote?", {"rag-intern"}),
        ("no_matches", Profile(city="Atlantis"), [], "Find FastAPI roles", set()),
    ]
    results = {}
    for name, profile, history, query, expected in cases:
        reply = respond(path, provider, profile, history, query)
        ids = {match.job.id for match in reply.matches}
        results[name] = {
            "engine": reply.engine,
            "tool_used": "search_jobs" in reply.tools_used,
            "expected_evidence": bool(ids & expected) if expected else not ids,
            "work_mode_respected": all(match.job.mode == "remote" for match in reply.matches),
            "job_ids": sorted(ids),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="Run retrieval and agent regression evaluations")
    parser.add_argument("--live", action="store_true", help="Use configured provider and incur API usage")
    args = parser.parse_args()
    offline = Provider()
    offline.key = None
    offline.embedding_model = ""
    provider = Provider() if args.live else offline
    if args.live and not provider.key:
        parser.error("--live requires OPENAI_API_KEY")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "eval.sqlite3"
        initialize(path)
        jobs = TypeAdapter(list[Job]).validate_json((FIXTURES / "jobs.json").read_text())
        import_snapshot(path, jobs, provider)
        results = {"lexical": evaluate(path, offline), "agent": agent_cases(path, provider)}
        if provider.embedding_model:
            results["hybrid"] = evaluate(path, provider)
        print(json.dumps(results, indent=2))
        return not all(
            case["tool_used"] and case["expected_evidence"] and case["work_mode_respected"]
            and (not args.live or case["engine"] == "llm")
            for case in results["agent"].values()
        )


if __name__ == "__main__":
    raise SystemExit(main())
