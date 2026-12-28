"""Từ điển phát âm. Âm tiết tiếng Việt theo quy tắc, từ nước ngoài đọc gần đúng theo chữ."""
from __future__ import annotations

import re

from ..vietnamese import INITIALS, VOWELS, expand_numbers, parse, split_tone

FOREIGN = dict(INITIALS) | {"f": "F", "j": "Z", "w": "V", "z": "Z", "q": "K", "sh": "SH"}


def tokens(text: str) -> list[str]:
    """Tách thành các từ viết thường, số đọc thành chữ, bỏ dấu câu."""
    words = re.findall(r"[^\W\d_]+", expand_numbers(text).lower())
    return [word for word in words if any(char.isalpha() for char in word)]


def is_vietnamese(word: str) -> bool:
    try:
        parse(word)
        return True
    except ValueError:
        return False


def pronounce(word: str) -> list[str]:
    """Chuỗi âm vị. Báo ValueError nếu từ không có chữ cái nào đọc được."""
    try:
        return parse(word).phones()
    except ValueError:
        pass
    base, _ = split_tone(word)
    phones: list[str] = []
    position = 0
    while position < len(base):
        if base[position] in VOWELS:
            phone = VOWELS[base[position]] + "1"
            if not phones or phones[-1] != phone:
                phones.append(phone)
            position += 1
            continue
        for size in (3, 2, 1):
            phone = FOREIGN.get(base[position:position + size])
            if phone:
                if not phones or phones[-1] != phone:
                    phones.append(phone)
                position += size
                break
        else:
            position += 1
    if not phones:
        raise ValueError(f"Không đọc được từ {word!r}")
    return phones
