import re


CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_PATTERN = re.compile(r"[ \t\r\f\v]+")
BLANK_LINES_PATTERN = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = CONTROL_CHARS_PATTERN.sub(" ", text)
    text = text.replace("\u00a0", " ")
    text = WHITESPACE_PATTERN.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = BLANK_LINES_PATTERN.sub("\n\n", text)
    return text.strip()
