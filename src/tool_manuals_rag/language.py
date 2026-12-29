"""Deciding which language to answer in.

Two things need it. The "I do not have that information" reply is written
by this application, not by the model, so the code picks its wording. And
the model is told outright which language to answer in, because asking it
to match the question is not reliable: it answered questions in English in
Spanish, in Bengali and in Arabic.

Two functions, and the difference between them matters:

* `written_in` answers "which of the two is this, if either", and returns
  None when it cannot say. Use it to check what came back.
* `detect_language` answers "which language should the reply be in", and
  falls back to English. Use it on a question.

They were one function, and that was a bug. A question is always answered
in some language, so falling back to English is right for a question; an
answer that fell back to English was *reported* as English, and the fall
back is exactly what happens on text the heuristic cannot read. Two answers
measured in this project came back in Bengali and in Arabic and were both
recorded as correct English. Text in another script is now None: unknown,
never English.

The heuristic itself is deliberately small: it counts common function
words and only distinguishes Spanish from English. Its remaining limit is
Latin-script languages - French or Italian would still be guessed as one
of the two - which is a real gap, and a smaller one than scoring an
answer in a script nobody can read as correct.
"""

import re
import unicodedata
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


def _is_latin(char: str) -> bool:
    """Whether a letter belongs to the Latin alphabet.

    By the character's Unicode name rather than by a range, so every
    accented Latin letter counts and no other script does.
    """
    return unicodedata.name(char, "").startswith("LATIN")


def written_in(text: str) -> Language | None:
    """Which of the two languages this text is in, or None if neither.

    None means the heuristic cannot read it, which is the honest answer for
    a script it does not cover. Returning English there is what let an
    answer in Arabic be counted as a correct English answer.

    A text is put to the word test only if most of its letters are Latin.
    Half is the cut: an answer in another script that quotes an English
    part number is still in the other script.
    """
    letters = [char for char in text if char.isalpha()]
    if letters and sum(1 for char in letters if _is_latin(char)) * 2 < len(letters):
        return None

    words = set(_WORD.findall(text.lower()))
    spanish = len(words & _SPANISH_MARKERS)
    english = len(words & _ENGLISH_MARKERS)
    if spanish > english:
        return "es"
    # A tie, including no markers at all, reads as English: "Every 50 hours"
    # and "0 to 40 degrees" have no function words to count, and English is
    # the language the manuals are written in.
    return "en"


def detect_language(text: str) -> Language:
    """The language a reply to this text should be written in.

    Never None: something has to be said even about a question in a script
    this heuristic cannot read, and English is the language of the manuals.
    """
    return written_in(text) or "en"
