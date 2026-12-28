"""How the knowledge base search embeds a question, and the articles it searches."""
import json

import pytest

from mock_bank import kb_vectors
from mock_bank.kb import embed_query


def test_question_is_embedded_with_its_own_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the articles' prefix the search still answers, only ranks worse, so nothing else notices."""
    embedded_texts: list[str] = []

    def remember_texts(texts: list[str]) -> list[list[float]]:
        embedded_texts.extend(texts)
        return [[1.0]]

    monkeypatch.setattr(kb_vectors, "embed", remember_texts)
    assert embed_query("card terms") == [1.0]
    assert embedded_texts == [f"{kb_vectors.QUERY_PREFIX}card terms"]


def test_vectors_file_holds_the_current_articles() -> None:
    """make seed loads the articles from the vectors' file, so an edited one needs make kb-vectors."""
    vectors_file_rows = json.loads(kb_vectors.OUT_FILE.read_text(encoding="utf-8"))
    embedded_articles = [{key: article[key] for key in ("source", "title", "body")} for article in vectors_file_rows]
    assert embedded_articles == kb_vectors.read_articles()
