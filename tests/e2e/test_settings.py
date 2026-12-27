"""The model settings the api reports to the eval runner."""
from core import config
from inference import describe_model_settings
from tests.e2e.clients import HTTP_CLIENT


def test_api_reports_its_model_settings() -> None:
    """The endpoint answers with every setting and with nothing else, such as a key."""
    reported_settings = HTTP_CLIENT.get(f"{config.BACKEND_URL}/api/settings").json()
    assert reported_settings.keys() == describe_model_settings().keys()
    assert reported_settings["provider_order"]
