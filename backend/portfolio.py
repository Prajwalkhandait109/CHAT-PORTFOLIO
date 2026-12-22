"""Retrieve public portfolio facts from the same catalog shown on the website."""

import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)
    title: str
    summary: str
    tags: list[str] = Field(min_length=1)
    keywords: list[str]

    @property
    def description(self) -> str:
        return f"{self.title} — {self.summary}\nTools and topics — {', '.join(self.tags)}"


@dataclass(frozen=True)
class Match:
    text: str
    sources: list[str]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


class Portfolio:
    def __init__(self, directory: Path):
        self.sections = {}
        for name in ("about", "experience", "skills"):
            content = (directory / f"{name}.txt").read_text(encoding="utf-8").strip()
            if not content:
                raise ValueError(f"Empty portfolio section: {name}")
            self.sections[name] = content

        self.projects = TypeAdapter(list[Project]).validate_json(
            (directory / "projects.json").read_bytes()
        )
        if not self.projects or len({p.title for p in self.projects}) != len(self.projects):
            raise ValueError("Expected a nonempty list of unique projects")
        self.sections["projects"] = "\n".join(
            f"• {p.title} — {p.summary.split('. ')[0].rstrip('.')}." for p in self.projects
        )
        self.sections["contact"] = (
            "Find Prajwal on GitHub at github.com/Prajwalkhandait109 or on LinkedIn "
            "at linkedin.com/in/prajwal-khandait-03a1a2256/."
        )

    def retrieve(self, question: str) -> Match:
        # Exact titles outrank partial matches. Generic terms such as AI and
        # Python alone should never select an arbitrary project.
        query = words(question)
        named = [p for p in self.projects if words(p.title) <= query]
        if named:
            return self._project_match(named)

        if query & {"certifications", "certification", "certificates", "certificate"}:
            return Match("Prajwal hasn’t listed any certifications in this portfolio.", [])

        terms = query - {"ai", "python", "to", "the", "a", "in", "and", "api", "computer", "vision"}
        scores = []
        for project in self.projects:
            title = words(project.title)
            related = words(" ".join(project.tags))
            # Names and project-specific terms are stronger than broad tags.
            strong = title | words(" ".join(project.keywords))
            score = 2 * len(terms & strong) + len(terms & (related - strong))
            if score:
                scores.append((score, project))

        topics = {
            "contact": {"contact", "reach", "linkedin", "github", "email", "connect"},
            "experience": {"experience", "intern", "internship", "job", "career", "company", "employer"},
            "skills": {"skills", "skill", "stack", "technologies", "languages", "tools", "tech"},
            "projects": {"projects", "project", "work", "built", "build", "portfolio"},
            "about": {"education", "degree", "background", "graduate", "available", "roles", "hiring"},
        }
        topics_found = [topic for topic, keys in topics.items() if keys & query]
        if scores and (max(s for s, _ in scores) >= 2 or "skills" not in topics_found):
            best = max(s for s, _ in scores)
            return self._project_match([p for s, p in scores if s == best][:3])
        if not topics_found:
            if query & (words(self.sections["skills"]) - {"and", "web", "language", "processing"}):
                topics_found = ["skills"]
            elif query & {"prajwal", "khandait", "hello", "hi", "hey", "yourself", "introduce"} or {"who", "you"} <= query:
                topics_found = ["about"]
            else:
                return Match("I can help with Prajwal’s projects, experience, skills or education.", [])
        if "experience" in topics_found and "projects" in topics_found and "projects" not in query:
            topics_found.remove("projects")
        return Match(
            "\n\n".join(self.sections[name] for name in topics_found),
            [name.capitalize() for name in topics_found],
        )

    @staticmethod
    def _project_match(projects: list[Project]) -> Match:
        return Match("\n\n".join(p.description for p in projects), [p.title for p in projects])
