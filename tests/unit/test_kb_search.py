"""How the knowledge base search embeds a question."""
import pytest

from kb import build_snapshot
from services.kb import embed_query


def test_question_is_embedded_with_its_own_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the articles' prefix the search still answers, only ranks worse, so nothing else notices."""
    embedded_texts: list[str] = []

    def remember_texts(texts: list[str]) -> list[list[float]]:
        embedded_texts.extend(texts)
        return [[1.0]]

    monkeypatch.setattr(build_snapshot, "embed", remember_texts)
    assert embed_query("card terms") == [1.0]
    assert embedded_texts == [f"{build_snapshot.QUERY_PREFIX}card terms"]
