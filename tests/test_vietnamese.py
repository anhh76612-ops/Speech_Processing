import pytest

from xltn.vietnamese import normalize, parse, read_number


@pytest.mark.parametrize("word, phones", [
    ("bật", "B AA6 T_C"), ("quạt", "K W A6 T_C"), ("hòa", "H W A2"), ("hoà", "H W A2"),
    ("gì", "Z I2"), ("giếng", "Z IE5 NG_C"), ("quốc", "K UO5 K_C"), ("nghiêng", "NG IE1 NG_C"),
    ("người", "NG UOW2 J_C"), ("cửa", "K UOW4"), ("yêu", "IE1 W_C"),
])
def test_phones(word, phones):
    assert " ".join(parse(word).phones()) == phones


def test_rejects_foreign_word():
    with pytest.raises(ValueError):
        parse("windows")


@pytest.mark.parametrize("number, text", [
    (0, "không"), (15, "mười lăm"), (21, "hai mươi mốt"), (24, "hai mươi tư"),
    (105, "một trăm linh năm"), (1005, "một nghìn không trăm linh năm"),
    (1_500_000, "một triệu năm trăm nghìn"), (2_000_000_000, "hai tỷ"),
])
def test_numbers(number, text):
    assert read_number(number) == text


def test_normalize():
    assert " ".join(normalize("Nhận 1.500.000đ lúc 9:05, tăng 3,5%.")) == (
        "nhận một triệu năm trăm nghìn đồng lúc chín giờ năm | tăng ba phẩy năm phần trăm |")
