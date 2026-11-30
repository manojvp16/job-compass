from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints

Short = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Mode = Literal["remote", "onsite", "hybrid"]
Kind = Literal["internship", "full-time"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Job(Input):
    id: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,80}$")]
    title: Short
    company: Short
    city: Short
    mode: Mode
    kind: Kind
    skills: list[Short] = Field(max_length=25)
    description: Annotated[str, StringConstraints(min_length=1, max_length=2500)]
    url: HttpUrl


class Profile(Input):
    skills: list[Short] = Field(default_factory=list, max_length=25)
    city: Short | None = None
    mode: Mode | None = None
    kind: Kind | None = None


class Search(Input):
    query: Query
    city: Short | None = None
    mode: Mode | None = None
    kind: Kind | None = None
    limit: int = Field(default=5, ge=1, le=10)


class Chat(Input):
    message: Query


class Draft(Input):
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2500)]
    job_ids: list[str] = Field(max_length=10)


class Match(BaseModel):
    job: Job
    matched_skills: list[str]
    skills_to_review: list[str]
    score: float


class Reply(BaseModel):
    answer: str
    matches: list[Match]
    engine: Literal["llm", "offline", "fallback"]
    tools_used: list[str]
