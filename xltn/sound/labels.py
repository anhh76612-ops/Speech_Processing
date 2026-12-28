"""Các lớp âm thanh lấy từ ESC-50, chia thành hai nhóm: động vật và nhiễu."""

ANIMALS = {
    "dog": "chó", "cat": "mèo", "chirping_birds": "chim hót", "crow": "quạ",
    "rooster": "gà trống", "hen": "gà mái", "cow": "bò", "pig": "lợn", "sheep": "cừu",
    "frog": "ếch", "insects": "côn trùng bay", "crickets": "dế",
}
NOISES = {
    "rain": "mưa", "wind": "gió", "thunderstorm": "sấm", "sea_waves": "sóng biển",
    "engine": "động cơ", "car_horn": "còi xe", "siren": "còi hú", "train": "tàu hỏa",
    "helicopter": "trực thăng", "airplane": "máy bay", "chainsaw": "cưa máy",
    "vacuum_cleaner": "máy hút bụi", "washing_machine": "máy giặt",
    "clock_alarm": "chuông báo thức", "glass_breaking": "vỡ kính", "fireworks": "pháo hoa",
    "door_wood_knock": "gõ cửa", "keyboard_typing": "gõ bàn phím", "crying_baby": "trẻ khóc",
    "footsteps": "bước chân",
}
NAMES = ANIMALS | NOISES
GROUPS = {"animal": "động vật", "noise": "nhiễu"}


def group_of(label: str) -> str:
    return "animal" if label in ANIMALS else "noise"
