"""Names for phone numbers, and the check every number passes before it is
sent to the phone.

The contacts file is a JSON object, name -> number:

    {"Mom": "+15551234567", "Alex Chen": "555-987-6543"}

It stays on the server; the phone never sees names. Without a file the agent
can still dial a number the person reads out.

`normalize_number` is the gate. A number reaches the modem inside an AT
command line (ATD<number>;), and it arrives here from speech recognition and
a language model, so only keypad characters are allowed through: an optional
leading +, then digits, * and #. The Pi checks the same thing again
(at_parse::is_dialable) before it dials.
"""

from __future__ import annotations

import json
import re

_DIALABLE = re.compile(r"\+?[0-9*#]{2,20}")
# What people and transcripts put between digits: "(555) 123-4567", "555.123.4567".
_PUNCTUATION = re.compile(r"[\s().\-]")


def normalize_number(text: str) -> str | None:
    """'(555) 123-4567' -> '5551234567'. None if it is not a phone number."""
    number = _PUNCTUATION.sub("", text)
    return number if _DIALABLE.fullmatch(number) else None


def spoken_number(number: str) -> str:
    """A number the way it is read aloud: digit by digit, in groups.

    A speech engine given "+15551234567" says "plus fifteen billion ...".
    """
    digits = number.lstrip("+")
    if not digits.isdigit():
        return " ".join(number)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]                 # North American number with its country code
    if len(digits) == 10:
        groups = [digits[:3], digits[3:6], digits[6:]]
    else:
        groups = [digits[start:start + 3] for start in range(0, len(digits), 3)]
    return ", ".join(" ".join(group) for group in groups)


def _same_number(left: str, right: str) -> bool:
    """Compare ignoring the + and a country code: the network reports a
    caller as +15551234567 where the file may say 555-123-4567."""
    left, right = left.lstrip("+"), right.lstrip("+")
    if min(len(left), len(right)) < 7:
        return left == right
    return left.endswith(right) or right.endswith(left)


class Contacts:
    def __init__(self, entries: dict[str, str] | None = None) -> None:
        self._numbers: dict[str, tuple[str, str]] = {}      # lowercase name -> (name, number)
        for name, raw in (entries or {}).items():
            number = normalize_number(str(raw))
            if number is None:
                raise ValueError(f"contact {name!r}: {raw!r} is not a phone number")
            self._numbers[" ".join(str(name).lower().split())] = (str(name), number)

    @classmethod
    def load(cls, path: str) -> "Contacts":
        with open(path, encoding="utf-8") as file:
            entries = json.load(file)
        if not isinstance(entries, dict):
            raise ValueError(f"{path}: expected a JSON object of name -> number")
        return cls(entries)

    def names(self) -> list[str]:
        return [name for name, _ in self._numbers.values()]

    def resolve(self, who: str) -> tuple[str, str] | None:
        """A name or a number -> (label to say, number to dial). None if
        it is neither a contact nor a phone number."""
        entry = self._numbers.get(" ".join(who.lower().split()))
        if entry:
            return entry
        number = normalize_number(who)
        if number is None:
            return None
        return (self.name_for(number) or spoken_number(number), number)

    def name_for(self, number: str) -> str | None:
        """Who a caller's number belongs to, if they are in the file."""
        number = normalize_number(number) or ""
        for name, known in self._numbers.values():
            if number and _same_number(number, known):
                return name
        return None

    def describe_caller(self, number: str | None) -> str:
        """For speaking: a contact's name, the digits, or 'an unknown number'."""
        if not number or normalize_number(number) is None:
            return "an unknown number"
        return self.name_for(number) or spoken_number(normalize_number(number))
