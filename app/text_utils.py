from __future__ import annotations

import re

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "the", "to", "was", "what", "when",
    "where", "which", "who", "why", "with", "would", "you", "your",
}


def normalize_token(token: str) -> str:
    token = token.lower().strip("'")
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith(("ches", "shes", "xes", "zes")):
        return token[:-2]
    if len(token) > 5 and token.endswith("ed"):
        base = token[:-2]
        return base + "e" if base.endswith(("v", "at", "iz")) else base
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 6 and token.endswith("ing"):
        base = token[:-3]
        return base[:-1] if len(base) > 2 and base[-1:] == base[-2:-1] else base
    return token


def tokenize(text: str, *, ignore_stop_words: bool = False) -> list[str]:
    values = [normalize_token(token) for token in re.findall(r"[a-z0-9]+", text.lower())]
    return [token for token in values if token and (not ignore_stop_words or token not in STOP_WORDS)]


def query_tokens(text: str) -> list[str]:
    """Add a small set of transparent lexical expansions for common question wording."""
    values = tokenize(text, ignore_stop_words=True)
    additions: list[str] = []
    expansions = {
        "need": ("include", "require"),
        "allowed": ("schedule", "time"),
        "window": ("schedule", "time"),
        "watch": ("monitor",),
        "resolve": ("healthy",),
        "assign": ("commander",),
    }
    for value in values:
        additions.extend(expansions.get(value, ()))
    if re.search(r"\broll(?:ed)?\s+back\b", text.lower()):
        additions.append("rollback")
    if {"change", "record"}.issubset(values):
        additions.extend(("release", "identifier"))
    return list(dict.fromkeys(values + additions))
