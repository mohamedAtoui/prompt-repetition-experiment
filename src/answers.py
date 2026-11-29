"""Conservative answer parsing, independent of GPU dependencies."""
import re


def extract_mc_answer(text: str) -> str:
    """Accept a leading choice or an explicit answer phrase, not letters in words."""
    text = text.strip()
    explicit = re.search(r"(?:the\s+)?(?:correct\s+)?answer\s*(?:is|:)\s*\(?([A-D])\)?(?:\b|$)",
                         text, re.IGNORECASE)
    if explicit:
        return explicit.group(1).upper()
    leading = re.match(r"^\(?([A-D])\)?(?:[.)\s:]|$)", text, re.IGNORECASE)
    return leading.group(1).upper() if leading else ""
