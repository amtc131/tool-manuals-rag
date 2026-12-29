"""Deciding which language to answer in.

Two things need it. The "I do not have that information" reply is written
by this application, not by the model, so the code picks its wording. And
the model is told outright which language to answer in, because asking it
to match the question is not reliable: it answered questions in English in
Spanish, in Bengali and in Arabic.

Three functions, and the difference between them matters:

* `written_in` answers "what is this text written in", with three outcomes
  that must not be confused: one of the two languages, "other" for a script
  it does not cover, or None when there is nothing to go on.
* `is_wrong_language` answers "is this text clearly not in the language it
  should be in". Use it to decide whether to retry or to fail.
* `detect_language` answers "which language should the reply be in", and
  falls back to English. Use it on a question.

They were one function, and that was a bug. A question is always answered
in some language, so falling back to English is right for a question; an
answer that fell back to English was *reported* as English, and the fall
back is exactly what happens on text the heuristic cannot read. Two answers
measured in this project came back in Bengali and in Arabic and were both
recorded as correct English. Text in another script is now None: unknown,
never English.

Not knowing is also kept apart from knowing. "450 Nm [1]" is a complete,
correct answer to a question asked in Spanish, and it holds no function
word in either language; reading it as English made the application retry
a good answer and then return 502 for it. An answer the heuristic cannot
read either way is not evidence of anything, so nothing is done about it.
Another script is different: that is positive evidence, and it is still
rejected.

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

#: What `written_in` can say about a piece of text. Three outcomes, not
#: two: a language, "other" for a script outside the two, and None for text
#: that gives the heuristic nothing to count. The caller has to handle all
#: three, because conflating any two of them has already caused a bug.
Reading = Language | Literal["other"] | None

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


def written_in(text: str) -> Reading:
    """What this text is written in, as far as the heuristic can tell.

    "other" for a script outside the two, None when there is nothing to
    count. Both used to come back as English, and each cost something: an
    answer in Arabic was recorded as a correct English answer, and a
    correct Spanish answer of two words was retried and then failed.

    A text is put to the word test only if most of its letters are Latin.
    Half is the cut: an answer in another script that quotes an English
    part number is still in the other script.
    """
    letters = [char for char in text if char.isalpha()]
    if letters and sum(1 for char in letters if _is_latin(char)) * 2 < len(letters):
        return "other"

    words = set(_WORD.findall(text.lower()))
    spanish = len(words & _SPANISH_MARKERS)
    english = len(words & _ENGLISH_MARKERS)
    if spanish > english:
        return "es"
    if english > spanish:
        return "en"
    # A tie, including no markers at all: "450 Nm [1]" and "0 to 40
    # degrees" have nothing to count. Saying English here is a guess that
    # reads as a measurement, and it was wrong often enough to matter.
    return None


def is_wrong_language(text: str, expected: Language) -> bool:
    """Whether this text is clearly not in the language it should be in.

    Clearly: only a reading that names a different language, or names
    another script, counts. Text with nothing to count is left alone,
    because acting on it costs a model call and can turn a correct answer
    into a refusal or an error.
    """
    reading = written_in(text)
    return reading is not None and reading != expected


def detect_language(text: str) -> Language:
    """The language a reply to this text should be written in.

    Never None: something has to be said even about a question in a script
    this heuristic cannot read, and English is the language of the manuals.
    Spanish only on clear evidence; everything else, English.
    """
    return "es" if written_in(text) == "es" else "en"
