"""Đổi qua lại giữa hệ số LPC và tần số phổ vạch (LSF).

LSF là cách viết khác của cùng bộ lọc LPC. Nội suy hoặc lấy trung bình trực tiếp hệ số LPC
có thể tạo ra bộ lọc mất ổn định; với LSF chỉ cần giữ đúng thứ tự tăng dần là luôn ổn định.
"""
from __future__ import annotations

import numpy as np


def from_lpc(lpc: np.ndarray) -> np.ndarray:
    """(n, p+1) hệ số [1, a1..ap], p chẵn -> (n, p) tần số trong (0, pi), tăng dần."""
    padded = np.pad(lpc, ((0, 0), (0, 1)))
    mirrored = padded[:, ::-1]
    angles = []
    for polynomial, trivial in ((padded + mirrored, [1.0, 1.0]), (padded - mirrored, [1.0, -1.0])):
        # Bỏ nghiệm hiển nhiên z = -1 hoặc z = 1, còn p/2 cặp nghiệm trên vòng tròn đơn vị.
        quotient = np.empty((len(lpc), polynomial.shape[1] - 1))
        carry = np.zeros(len(lpc))
        for k in range(quotient.shape[1]):
            carry = polynomial[:, k] - trivial[1] * carry
            quotient[:, k] = carry
        quotient /= quotient[:, :1]
        size = quotient.shape[1] - 1
        companion = np.zeros((len(lpc), size, size))
        companion[:, 0] = -quotient[:, 1:]
        companion[:, np.arange(1, size), np.arange(size - 1)] = 1
        angle = np.sort(np.abs(np.angle(np.linalg.eigvals(companion))), axis=1)
        angles.append(angle[:, ::2])
    return np.sort(np.concatenate(angles, axis=1), axis=1)


def stabilize(lsf: np.ndarray, gap: float = 0.01) -> np.ndarray:
    """Sắp tăng dần và giữ khoảng cách tối thiểu, để bộ lọc chắc chắn ổn định."""
    order = np.arange(lsf.shape[1])
    lsf = np.sort(lsf, axis=1) - gap * order
    lsf = np.maximum.accumulate(np.maximum(lsf, gap), axis=1) + gap * order
    excess = np.maximum(lsf[:, -1:] - (np.pi - gap), 0)
    return lsf - excess * (order + 1) / lsf.shape[1]


def to_lpc(lsf: np.ndarray) -> np.ndarray:
    count = len(lsf)

    def build(frequencies, trivial):
        polynomial = np.tile(np.array(trivial, dtype=float), (count, 1))
        for column in frequencies.T:
            out = np.pad(polynomial, ((0, 0), (0, 2)))
            out[:, 1:-1] -= 2 * np.cos(column)[:, None] * polynomial
            out[:, 2:] += polynomial
            polynomial = out
        return polynomial

    total = build(lsf[:, ::2], [1, 1]) + build(lsf[:, 1::2], [1, -1])
    return total[:, :-1] / 2


def sharpen(lsf: np.ndarray, amount: float) -> np.ndarray:
    """Kéo các cặp LSF gần nhau lại gần thêm: đỉnh formant nhọn hơn."""
    if not amount:
        return lsf
    edges = np.pad(lsf, ((0, 0), (1, 1)), constant_values=((0, 0), (0, np.pi)))
    left, right = np.diff(edges, axis=1)[:, :-1], np.diff(edges, axis=1)[:, 1:]
    # Dịch về phía láng giềng gần hơn, tỷ lệ với độ chênh giữa hai khoảng cách.
    return lsf + amount * (right - left) / (left + right) * -np.minimum(left, right)
