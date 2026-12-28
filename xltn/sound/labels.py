"""Tên hiển thị và nhóm của từng lớp âm thanh, đọc từ config.toml."""
from ..config import CONFIG

GROUPS: dict[str, dict[str, str]] = CONFIG["sound"]["groups"]
NAMES = {label: name for members in GROUPS.values() for label, name in members.items()}
GROUP_OF = {label: group for group, members in GROUPS.items() for label in members}
ANIMALS = "động vật"  # tên nhóm trong config.toml
OTHER = "âm thanh khác"
