"""Phân tích âm tiết tiếng Việt: chữ viết -> âm đầu, âm đệm, âm chính, âm cuối, thanh điệu.

Dùng chung cho từ điển phát âm của phần nhận dạng và cho phần tổng hợp tiếng nói.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Dấu thanh (ký tự tổ hợp Unicode) -> số hiệu thanh. 1 là thanh ngang.
TONE_MARKS = {"\u0300": 2, "\u0303": 3, "\u0309": 4, "\u0301": 5, "\u0323": 6}
TONE_NAMES = {1: "ngang", 2: "huyền", 3: "ngã", 4: "hỏi", 5: "sắc", 6: "nặng"}

# Thứ tự quan trọng: chuỗi dài được thử trước.
INITIALS = [
    ("ngh", "NG"), ("ng", "NG"), ("nh", "NH"), ("ch", "CH"), ("tr", "TR"), ("th", "TH"),
    ("ph", "F"), ("kh", "KH"), ("gh", "G"), ("g", "G"), ("d", "Z"), ("r", "R"), ("đ", "D"),
    ("b", "B"), ("t", "T"), ("c", "K"), ("k", "K"), ("m", "M"), ("n", "N"), ("l", "L"),
    ("v", "V"), ("x", "S"), ("s", "SH"), ("h", "H"), ("p", "P"),
]
FINALS = [("ng", "NG"), ("nh", "NH"), ("ch", "K"), ("c", "K"), ("m", "M"), ("n", "N"),
          ("p", "P"), ("t", "T")]
DIPHTHONGS = {"iê": "IE", "ia": "IE", "yê": "IE", "ya": "IE", "uô": "UO", "ua": "UO",
              "ươ": "UOW", "ưa": "UOW"}
VOWELS = {"a": "A", "ă": "AW", "â": "AA", "e": "E", "ê": "EE", "i": "I", "y": "I",
          "o": "O", "ô": "OO", "ơ": "OW", "u": "U", "ư": "UW"}


@dataclass(frozen=True)
class Syllable:
    initial: str | None
    glide: bool
    nucleus: str
    final: str | None
    tone: int

    def phones(self) -> list[str]:
        """Chuỗi âm vị cho HMM. Thanh điệu gắn vào âm chính, ví dụ `A5`."""
        out = [self.initial] if self.initial else []
        if self.glide:
            out.append("W")
        out.append(f"{self.nucleus}{self.tone}")
        if self.final:
            # Âm cuối không bật hơi nên tách khỏi âm đầu cùng tên.
            out.append(f"{self.final}_C")
        return out


def split_tone(word: str) -> tuple[str, int]:
    """Tách dấu thanh, giữ lại dấu của nguyên âm (ă, â, ê, ô, ơ, ư)."""
    tone, kept = 1, []
    for char in unicodedata.normalize("NFD", word.lower()):
        if char in TONE_MARKS:
            tone = TONE_MARKS[char]
        else:
            kept.append(char)
    return unicodedata.normalize("NFC", "".join(kept)), tone


def parse(word: str) -> Syllable:
    """Phân tích một âm tiết. Báo ValueError nếu không phải âm tiết tiếng Việt."""
    base, tone = split_tone(word)
    initial, rest, glide = None, base, False
    if base.startswith("qu"):
        initial, rest, glide = "K", base[2:], True
        if rest and rest[0] in "ôu":  # quốc
            glide = False
            rest = "u" + rest if rest[0] == "ô" else rest
    elif base.startswith("gi"):
        # "gì", "gìn": i là âm chính; "già", "giêng": gi là âm đầu.
        initial = "Z"
        rest = base[2:]
        if not rest or rest[0] not in VOWELS:
            rest = "i" + rest
        elif rest[0] == "ê":
            rest = "i" + rest
    else:
        for spelling, phone in INITIALS:
            if base.startswith(spelling):
                initial, rest = phone, base[len(spelling):]
                break

    if not glide and len(rest) >= 2 and (
        (rest[0] == "o" and rest[1] in "aăe") or (rest[0] == "u" and rest[1] in "âêơy")
    ):
        glide, rest = True, rest[1:]

    for spelling, nucleus in DIPHTHONGS.items():
        if rest.startswith(spelling):
            tail = rest[len(spelling):]
            break
    else:
        if not rest or rest[0] not in VOWELS:
            raise ValueError(f"Không phải âm tiết tiếng Việt: {word!r}")
        nucleus, tail = VOWELS[rest[0]], rest[1:]
        if tail == "ô" or tail == "o":  # xoong, boong
            tail = tail[1:]
        elif tail.startswith("o") and tail[1:] == "ng":
            tail = "ng"
        if nucleus == "A" and tail in ("y", "u", "nh", "ch"):
            nucleus = "AW"  # ay, au, anh, ach có a ngắn
    final = None
    if tail in ("i", "y"):
        final = "J"
    elif tail in ("o", "u"):
        final = "W"
    elif tail:
        final = dict(FINALS).get(tail)
        if final is None:
            raise ValueError(f"Không phải âm tiết tiếng Việt: {word!r}")
    return Syllable(initial, glide, nucleus, final, tone)


DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()


def read_number(number: int) -> str:
    """Đọc số nguyên không âm nhỏ hơn 10^15."""
    if number == 0:
        return "không"
    if number >= 10**15:
        return " ".join(DIGITS[int(d)] for d in str(number))
    groups = []
    while number:
        number, group = divmod(number, 1000)
        groups.append(group)
    units = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ"]
    words: list[str] = []
    for index in range(len(groups) - 1, -1, -1):
        if groups[index]:
            words.append(_read_group(groups[index], full=index < len(groups) - 1))
            words.append(units[index])
        elif index == 3 and len(groups) == 5:
            words.append("tỷ")
    return re.sub(r"\bnghìn tỷ (.*)\btỷ\b", r"nghìn \1tỷ", " ".join(words)).strip()


def _read_group(group: int, full: bool) -> str:
    hundred, ten, unit = group // 100, group // 10 % 10, group % 10
    words = [DIGITS[hundred], "trăm"] if hundred or full else []
    if ten == 0 and unit and words:
        words += ["linh", DIGITS[unit]]
    elif ten == 0 and unit:
        words.append(DIGITS[unit])
    elif ten:
        words += ["mười"] if ten == 1 else [DIGITS[ten], "mươi"]
        if unit:
            special = {5: "lăm"}
            if ten > 1:
                special |= {1: "mốt", 4: "tư"}
            words.append(special.get(unit, DIGITS[unit]))
    return " ".join(words)


LETTERS = {"f": "ép", "j": "gi", "w": "vê kép", "z": "dét"}
PAUSE = "|"


def expand_numbers(text: str) -> str:
    """Viết số, giờ, tiền và phần trăm thành chữ, giữ nguyên phần còn lại."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", text)  # 1.500.000 -> 1500000
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", r"\1 giờ \2", text)
    text = re.sub(r"(\d+),(\d+)", r"\1 phẩy \2", text)
    text = re.sub(r"(?<=\d)\s*(?:đ|vnd|vnđ)\b", " đồng", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=\d)\s*%", " phần trăm", text)
    text = re.sub(r"\d+", lambda m: f" {read_number(int(m.group()))} ", text)
    return re.sub(r" +", " ", text)


def normalize(text: str) -> list[str]:
    """Chuẩn hoá văn bản thành danh sách âm tiết; dấu câu thành `PAUSE`."""
    text = expand_numbers(text).lower()
    tokens = []
    for token in re.findall(r"[^\W\d_]+|[.,;:!?\n]", text):
        if not token[0].isalpha():
            if tokens and tokens[-1] != PAUSE:
                tokens.append(PAUSE)
            continue
        try:
            parse(token)
            tokens.append(token)
        except ValueError:
            tokens += _spell(token)
    return tokens


def _spell(token: str) -> list[str]:
    """Đánh vần từng chữ cho từ không phải tiếng Việt (viết tắt, tên nước ngoài)."""
    names = {"b": "bê", "c": "xê", "d": "dê", "đ": "đê", "g": "gờ", "h": "hát", "k": "ca",
             "l": "lờ", "m": "mờ", "n": "nờ", "p": "pê", "q": "cu", "r": "rờ", "s": "sờ",
             "t": "tê", "v": "vê", "x": "ích", **LETTERS}
    out = []
    for char in token:
        out += names.get(char, char if char in VOWELS else "").split()
    return out
