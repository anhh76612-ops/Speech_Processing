"""Quy tắc âm vị -> formant -> hệ số LPC.

Mỗi formant (tần số F, băng thông B) là một cặp cực liên hợp của bộ lọc 1/A(z):
    z = exp(-pi*B/fs) * exp(+-j*2*pi*F/fs)
nên nhân các đa thức bậc hai lại sẽ ra trực tiếp hệ số LPC, không cần bản ghi âm nào.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..vietnamese import Syllable
from .lpc import HOP, RATE

HIGH = [(3500, 180), (4500, 250), (5500, 350)]
VOWEL_WIDTHS = (70, 90, 130)

# F1, F2, F3 của giọng nam (Hz)
VOWELS = {
    "I": (300, 2250, 3000), "EE": (420, 2050, 2800), "E": (620, 1800, 2550),
    "A": (780, 1350, 2500), "AW": (740, 1450, 2500), "AA": (560, 1350, 2450),
    "OW": (500, 1300, 2450), "UW": (340, 1400, 2350), "O": (600, 950, 2450),
    "OO": (440, 800, 2400), "U": (330, 750, 2300),
}
DIPHTHONGS = {"IE": ("I", (480, 1750, 2600)), "UO": ("U", (480, 1000, 2400)),
              "UOW": ("UW", (520, 1300, 2450))}
SHORT = {"AW", "AA"}

# F2 mà nguyên âm trượt từ đó tới (hoặc trượt về đó) tuỳ vị trí cấu âm.
LOCUS = {"labial": 900, "alveolar": 1750, "palatal": 2200, "velar": 1500}


@dataclass(frozen=True)
class Consonant:
    place: str
    closure: float = 0.0         # giây im lặng (hoặc rung thanh) trước khi bật
    voiced_closure: bool = False
    noise: float = 0.0           # giây có tiếng xát hoặc bật hơi
    noise_level: float = 0.0
    noise_poles: tuple = ()      # rỗng nghĩa là dùng formant của nguyên âm (h, th)
    voicing: float = 0.0         # độ hữu thanh của đoạn xát
    resonance: tuple = ()        # formant của âm mũi, âm bên
    resonance_time: float = 0.0


S_POLES = ((4800, 500), (5800, 600), (6800, 900))
SH_POLES = ((2700, 350), (3600, 450), (5200, 900))
F_POLES = ((1500, 1500), (4500, 2500), (6800, 2000))
KH_POLES = ((1500, 250), (2700, 600), (4200, 1200))

CONSONANTS = {
    "B": Consonant("labial", 0.07, True),
    "D": Consonant("alveolar", 0.07, True),
    "P": Consonant("labial", 0.07, noise=0.01, noise_level=0.15, noise_poles=F_POLES),
    "T": Consonant("alveolar", 0.07, noise=0.012, noise_level=0.3, noise_poles=S_POLES),
    "K": Consonant("velar", 0.07, noise=0.025, noise_level=0.25, noise_poles=KH_POLES),
    "TH": Consonant("alveolar", 0.06, noise=0.075, noise_level=0.12),
    "CH": Consonant("palatal", 0.06, noise=0.045, noise_level=0.25, noise_poles=SH_POLES),
    "TR": Consonant("palatal", 0.06, noise=0.055, noise_level=0.28, noise_poles=SH_POLES),
    "F": Consonant("labial", noise=0.11, noise_level=0.10, noise_poles=F_POLES),
    "S": Consonant("alveolar", noise=0.13, noise_level=0.22, noise_poles=S_POLES),
    "SH": Consonant("palatal", noise=0.13, noise_level=0.25, noise_poles=SH_POLES),
    "KH": Consonant("velar", noise=0.10, noise_level=0.16, noise_poles=KH_POLES),
    "H": Consonant("velar", noise=0.08, noise_level=0.12),
    "V": Consonant("labial", noise=0.08, noise_level=0.25, voicing=0.9,
                   noise_poles=((280, 80), (1000, 200), (2300, 300))),
    "Z": Consonant("alveolar", noise=0.09, noise_level=0.22, voicing=0.6,
                   noise_poles=((280, 80), (1750, 250), (4800, 700))),
    "R": Consonant("palatal", noise=0.09, noise_level=0.25, voicing=0.7,
                   noise_poles=((300, 80), (1600, 200), (2600, 350))),
    "G": Consonant("velar", noise=0.07, noise_level=0.25, voicing=0.85,
                   noise_poles=((280, 80), (1450, 200), (2400, 300))),
    "L": Consonant("alveolar", resonance=(360, 1250, 2700), resonance_time=0.07),
    "M": Consonant("labial", resonance=(270, 1000, 2200), resonance_time=0.08),
    "N": Consonant("alveolar", resonance=(270, 1600, 2600), resonance_time=0.08),
    "NH": Consonant("palatal", resonance=(270, 2150, 2900), resonance_time=0.09),
    "NG": Consonant("velar", resonance=(270, 1300, 2500), resonance_time=0.09),
}


@dataclass
class Point:
    """Trạng thái của bộ máy phát âm tại một thời điểm; các khung ở giữa được nội suy."""
    time: float
    poles: list[tuple[float, float]]
    level: float
    voicing: float


def _poles(formants, widths=VOWEL_WIDTHS) -> list[tuple[float, float]]:
    return list(zip(formants, widths)) + HIGH


def _noise_poles(poles) -> list[tuple[float, float]]:
    # Ba cực rộng còn lại gần như phẳng, chỉ để mọi khung có cùng bậc LPC.
    return list(poles) + [(2000, 4000), (4000, 4000), (6000, 4000)]


def _toward_locus(formants, place: str, amount: float = 0.6) -> tuple:
    f1, f2, f3 = formants
    return (f1 + amount * (250 - f1), f2 + amount * (LOCUS[place] - f2), f3)


def syllable_points(syllable: Syllable, duration: float) -> tuple[list[Point], float]:
    """Các điểm điều khiển của một âm tiết và thời điểm phần hữu thanh bắt đầu."""
    if syllable.nucleus in DIPHTHONGS:
        start_name, end = DIPHTHONGS[syllable.nucleus]
        start = VOWELS[start_name]
    else:
        start = end = VOWELS[syllable.nucleus]
    if syllable.nucleus == "O" and syllable.final in ("NG", "K"):
        start, end = (720, 1150, 2450), (480, 850, 2400)  # "ong", "oc" đọc gần như "aong"
    points: list[Point] = []
    time = 0.0

    def hold(length: float, poles, level: float, voicing: float) -> None:
        nonlocal time
        points.append(Point(time, poles, level, voicing))
        time += length
        points.append(Point(time - 1e-4, poles, level, voicing))

    onset = VOWELS["U"] if syllable.glide else start
    consonant = CONSONANTS.get(syllable.initial)
    if consonant:
        if consonant.closure:
            level = 0.12 if consonant.voiced_closure else 0.0
            hold(consonant.closure, _poles((220, *onset[1:]), (80, 400, 500)), level, 1.0)
        if consonant.noise:
            poles = (_noise_poles(consonant.noise_poles) if consonant.noise_poles
                     else _poles(onset, (200, 150, 200)))
            hold(consonant.noise, poles, consonant.noise_level, consonant.voicing)
        if consonant.resonance:
            hold(consonant.resonance_time, _poles(consonant.resonance, (80, 200, 250)), 0.35, 1.0)
    voiced_from = time
    if consonant and (consonant.voiced_closure or consonant.resonance or consonant.voicing):
        voiced_from = 0.0

    # Phần vần: âm đệm -> âm chính -> âm cuối, thời lượng còn lại chia cho chúng.
    body = max(duration - time, 0.12)
    final = syllable.final
    onset_target = _toward_locus(onset, consonant.place) if consonant else onset
    points.append(Point(time, _poles(onset_target), 0.6 if consonant else 0.3, 1.0))
    ramp = 0.045
    if syllable.glide:
        points.append(Point(time + 0.03, _poles(onset), 0.7, 1.0))
        ramp = 0.09
    points.append(Point(time + ramp, _poles(start), 1.0, 1.0))
    if final is None:
        points.append(Point(time + body * 0.7, _poles(end), 0.9, 1.0))
        points.append(Point(time + body, _poles(end), 0.0, 1.0))
    elif final in ("J", "W"):
        target = VOWELS["I" if final == "J" else "U"]
        steady = 0.3 if syllable.nucleus in SHORT else 0.5
        points.append(Point(time + body * steady, _poles(end), 1.0, 1.0))
        points.append(Point(time + body * 0.85, _poles(target), 0.7, 1.0))
        points.append(Point(time + body, _poles(target), 0.0, 1.0))
    else:
        coda = CONSONANTS[final]
        nasal = bool(coda.resonance)
        steady = 0.3 if syllable.nucleus in SHORT else 0.5
        if not nasal:
            body *= 0.75  # âm tiết khép p, t, k ngắn hơn
            steady += 0.25
        # Sau o, ô, u thì ng/c khép cả môi nên F2 đi xuống thay vì đi lên.
        rounded = final in ("NG", "K") and syllable.nucleus in ("O", "OO", "U")
        closing = _toward_locus(end, "labial" if rounded else coda.place)
        points.append(Point(time + body * steady, _poles(end), 1.0, 1.0))
        points.append(Point(time + body * steady + 0.05, _poles(closing), 0.7, 1.0))
        if nasal:
            resonance = (270, 900, 2300) if rounded else coda.resonance
            murmur = _poles(resonance, (80, 200, 250))
            points.append(Point(time + body * steady + 0.06, murmur, 0.4, 1.0))
            points.append(Point(time + body, murmur, 0.0, 1.0))
        else:
            points.append(Point(time + body * steady + 0.06, _poles(closing), 0.0, 1.0))
            time += body * steady + 0.06
            points.append(Point(time + 0.06, _poles(closing), 0.0, 1.0))
            return points, voiced_from
    return points, voiced_from


def render_points(points: list[Point]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nội suy theo khung 5 ms. Trả về (hệ số LPC, mức âm lượng, độ hữu thanh)."""
    times = np.array([p.time for p in points])
    count = max(2, round(times[-1] * RATE / HOP))
    grid = (np.arange(count) + 0.5) * HOP / RATE
    table = np.array([[x for pole in p.poles for x in pole] for p in points], dtype=float)
    poles = np.stack([np.interp(grid, times, column) for column in table.T], axis=1)
    level = np.interp(grid, times, [p.level for p in points])
    voicing = np.interp(grid, times, [p.voicing for p in points])
    lpc = np.array([poles_to_lpc(row.reshape(-1, 2), 0.93 * v)
                    for row, v in zip(poles, voicing)])
    return lpc, level, voicing


def poles_to_lpc(poles: np.ndarray, tilt: float) -> np.ndarray:
    """Nhân các cặp cực thành A(z); `tilt` là cực thực mô phỏng độ dốc phổ của thanh môn."""
    coefficients = np.array([1.0, -tilt])
    for frequency, width in poles:
        radius = np.exp(-np.pi * width / RATE)
        angle = 2 * np.pi * frequency / RATE
        coefficients = np.convolve(
            coefficients, [1.0, -2 * radius * np.cos(angle), radius**2])
    return coefficients
