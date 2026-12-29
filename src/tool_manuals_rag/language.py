"""Deciding which language to answer in.

The model is told to answer in the language of the question, which modern
models do well. But the "I do not have that information" reply is written by
this application, not by the model, so the code has to pick its wording.

This is a deliberately small heuristic: it counts common function words and
only distinguishes Spanish from English. Anything else falls back to
English. A real language detector is a dependency this project does not
need to answer two-language questions about three manuals.
"""

import re
from typing import Literal

Language = Literal["es", "en"]

_WORD = re.compile(r"[a-záéíóúñü]+")

# Function words, not content words: "torque" and "chuck" appear in both
# languages, "cuánto" and "should" do not.
_SPANISH_MARKERS = frozenset(
    {
        "que", "qué", "como", "cómo", "cuando", "cuándo", "donde", "dónde",
        "cual", "cuál", "cuanto", "cuánto", "cuantas", "cuántas", "por",
        "para", "del", "los", "las", "una", "unos", "unas", "con", "sin",
        "debo", "puedo", "necesito", "sirve", "hacer", "son", "mis", "sobre",
        "cada", "desde", "hasta", "muy", "más", "pero", "porque", "este",
        "esta", "estos", "estas", "tiene", "tengo", "hay", "cuál",
    }
)
_ENGLISH_MARKERS = frozenset(
    {
        "what", "how", "when", "where", "which", "who", "why", "the", "an",
        "do", "does", "did", "should", "can", "could", "is", "are", "was",
        "my", "of", "for", "to", "and", "with", "without", "from", "every",
        "often", "many", "much", "there", "this", "these", "about", "have",
        "has", "need", "must",
    }
)


def detect_language(text: str) -> Language:
    """Return the language to answer in: Spanish or English.

    Ties and texts with no recognisable function words return English, which
    is the language the manuals are written in.
    """
    words = set(_WORD.findall(text.lower()))
    spanish = len(words & _SPANISH_MARKERS)
    english = len(words & _ENGLISH_MARKERS)
    return "es" if spanish > english else "en"
