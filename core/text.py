"""Text as the word rules read it."""


def normalize_for_matching(text: str) -> str:
    """Return the text in lower case, with straight apostrophes and single spaces."""
    # Phones and models write "can’t" with a curly apostrophe, the rules say "can't".
    return " ".join(text.lower().replace("’", "'").split())
