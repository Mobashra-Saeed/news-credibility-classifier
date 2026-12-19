import re
import string


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HTML_PATTERN = re.compile(r"<[^>]*>")
BRACKET_PATTERN = re.compile(r"\[.*?\]")
REUTERS_DATELINE_PATTERN = re.compile(
    r"^\s*.{0,60}?\(reuters\)\s*(?:-|–|—|�)\s*", flags=re.IGNORECASE
)
REUTERS_IDENTIFIER_PATTERN = re.compile(
    r"\(reuters\)|\breuters\b", flags=re.IGNORECASE
)
WHITESPACE_PATTERN = re.compile(r"\s+")
NON_WORD_PATTERN = re.compile(r"\W")
PUNCTUATION_PATTERN = re.compile(r"[%s]" % re.escape(string.punctuation))
DIGIT_TOKEN_PATTERN = re.compile(r"\w*\d\w*")


def normalize_text(text):
    text = URL_PATTERN.sub(" ", text)
    text = HTML_PATTERN.sub(" ", text)
    text = REUTERS_DATELINE_PATTERN.sub("", text, count=1)
    text = REUTERS_IDENTIFIER_PATTERN.sub(" ", text)
    text = text.lower()
    text = BRACKET_PATTERN.sub(" ", text)
    text = NON_WORD_PATTERN.sub(" ", text)
    text = PUNCTUATION_PATTERN.sub("", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = DIGIT_TOKEN_PATTERN.sub("", text)
    return WHITESPACE_PATTERN.sub(" ", text).strip()
