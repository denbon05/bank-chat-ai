"""The PDP's sessions; opening one writes nothing to the journal, so no database is needed."""
import pytest

from pdp.service import PolicyService, SubjectMismatchError

ANNA_SUBJECT = {"sub": "u_4f2a", "role": "client", "scopes": ["accounts:read", "cards:write"]}


def test_reopened_session_stays_with_its_subject() -> None:
    """A second open keeps the session with its cards and history; another subject is refused."""
    service = PolicyService()
    session = service.open_session("s_1", ANNA_SUBJECT)

    assert service.open_session("s_1", dict(ANNA_SUBJECT)) is session
    with pytest.raises(SubjectMismatchError):
        service.open_session("s_1", {**ANNA_SUBJECT, "sub": "u_9b1c"})
