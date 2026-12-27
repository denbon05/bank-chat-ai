"""The names the masker hides, read from a real database."""
from openai import AsyncOpenAI

from core import seed
from inference.anonymizer import MaskedAsyncOpenAI


def test_masked_client_knows_the_banks_clients() -> None:
    """Without names of its own a masked client hides those in the clients table."""
    seed.seed()
    masked_client = MaskedAsyncOpenAI(AsyncOpenAI(base_url="http://stub/v1", api_key="none"))
    assert masked_client.load_client_names() == ["Анна", "Борис"]
