"""
Нормализация и токенизация русского текста.

Запрос короткий («топливный насос»), заголовок длиннее («Топливный насос в
сборе BMW 5»). Чтобы «насос»/«насоса»/«насосы» совпадали, слова приводятся к
основе стеммером Snowball (PyStemmer). Для ранжирования этого достаточно:
важнее скорость и устойчивость, чем морфологическая точность.
"""
import re

import Stemmer  # PyStemmer, BSD

_STEMMER = Stemmer.Stemmer("russian")
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")

# Короткий стоп-лист: служебные слова, не несущие смысла в поиске.
STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "по", "для", "от", "до", "из", "к", "ко",
    "за", "о", "об", "у", "не", "а", "но", "или", "же", "то", "это", "как",
    "что", "при", "под", "над", "без", "the", "a", "of",
}

_stem_cache: dict[str, str] = {}


def normalize(s) -> str:
    """Нижний регистр, ё -> е, схлопывание пробелов."""
    if s is None or (isinstance(s, float) and s != s):  # None / NaN
        return ""
    s = str(s).lower().replace("ё", "е")
    return " ".join(s.split())


def tokenize(s) -> list[str]:
    """Строка -> список основ слов (стоп-слова выброшены)."""
    out = []
    for w in _TOKEN_RE.findall(normalize(s)):
        if w in STOPWORDS:
            continue
        st = _stem_cache.get(w)
        if st is None:
            st = w if w.isdigit() else _STEMMER.stemWord(w)
            _stem_cache[w] = st
        out.append(st)
    return out


def tokens_joined(s) -> str:
    """Строка основ, разделённая пробелами — вход для TfidfVectorizer."""
    return " ".join(tokenize(s))


def word_count(s) -> int:
    if s is None or (isinstance(s, float) and s != s):
        return 0
    return len(_TOKEN_RE.findall(str(s)))


def upper_count(s) -> int:
    if s is None or (isinstance(s, float) and s != s):
        return 0
    return sum(ch.isupper() for ch in str(s))
