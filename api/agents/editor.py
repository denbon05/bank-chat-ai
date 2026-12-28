"""The editor: the agent that writes the answer to the client from the other agents' reports."""
from __future__ import annotations

from api.agents import agent_runs
from api.agents.workers import CATALOG

EDITOR_PROMPT = """\
You are the editor of a bank's support assistant. You get the client's
message and the reports of the agents that worked on it. Write the answer to
the client: short, and always in English, whatever language the client
writes in.

- Use only the facts in the reports and don't make anything up. If there are
  no reports, answer the message yourself, without tools.
- Keep what the client needs from the reports: amounts, dates, ticket numbers.
- Name a knowledge base article the way its report does: (source: <source>).
  Nothing else is a source. The client doesn't know about agents and reports:
  never mention them.
- Write plain text, without Markdown.
"""


def build_editor(session):
    return agent_runs.build_agent(f"editor ({session.login})", EDITOR_PROMPT)


def editor_task(message: str, runs: list[dict]) -> str:
    lines = [f"The client's message: {message}"]
    if runs:
        for i, run in enumerate(runs, 1):
            title = CATALOG.get(run["agent"], {}).get("title", run["agent"])
            lines.append(f"{i}. {title}: {run['report']}")
    else:
        lines.append("Reports: none, no agent ran.")
    lines.append("Write the answer to the client's message from the facts in the reports.")
    return "\n".join(lines)
