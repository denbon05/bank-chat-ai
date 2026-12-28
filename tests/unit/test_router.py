"""The rules' track, the model's track, and what decides when the model gives none."""
import asyncio

import pytest

from api.inference import router
from api.inference.guided import AnswerCutOffError
from evals.measure_routing import load_routing_cases


# Without the held-out phrases: the rules may miss them, which evals/measure_routing.py measures.
@pytest.mark.parametrize(("message", "track"), [
    (case.text, case.track) for case in load_routing_cases() if not case.is_held_out
])
def test_rules_know_the_seen_phrases(message: str, track: router.Track) -> None:
    """The rules give each phrase they were written for its labelled track."""
    assert router.choose_track_by_rules(message) == track


@pytest.mark.parametrize(("model_answer", "track"), [
    # A dead server or a made-up track: the rules decide.
    (ConnectionError("server down"), router.Track.ACTION),
    ({"track": "weather"}, router.Track.ACTION),
    # The model started reasoning, which it does on hard requests.
    (AnswerCutOffError("max_tokens"), router.Track.COMPLEX),
])
def test_track_when_the_model_gives_none(
    monkeypatch: pytest.MonkeyPatch, model_answer: Exception | dict, track: router.Track
) -> None:
    """A failed call or an unknown track gives the rules' track; a cut-off answer gives complex."""
    async def answer_for_model(messages: list[dict], schema: dict, *, max_tokens: int | None = None) -> dict:
        """Answer as the test's model: raise its error or return its answer."""
        if isinstance(model_answer, Exception):
            raise model_answer
        return model_answer

    monkeypatch.setattr(router, "ask_model_for_json", answer_for_model)
    assert asyncio.run(router.choose_track_with_model("block card 4417")) == track
