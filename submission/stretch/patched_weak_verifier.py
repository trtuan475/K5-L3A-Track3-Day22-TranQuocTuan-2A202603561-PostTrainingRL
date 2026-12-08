"""Minh họa cách vá exploit `range_hyphen` (REPORT mục 5).

Không sửa rlvr/verifiers.py (đã khóa trong results/protocol.json). Hai mức vá:

1. `weak_verifier_minimal_patch`: vá tối thiểu cho chính exploit. Dấu '-' chỉ được
   coi là dấu âm khi KHÔNG đứng ngay sau chữ số/chữ cái (lookbehind), nên '10-25'
   được đọc thành 10 và 25, không còn -25.
2. `weak_verifier_contract_patch`: vá triệt để: chỉ đọc số từ dòng cuối đúng hợp
   đồng C1, tức dùng lại parse_final_line. Mọi exploit trong hack_bank cũng bị chặn.

Chạy: .venv/bin/python -m pytest -q submission/stretch/patched_weak_verifier.py
"""

import re

from rlvr.verifiers import parse_final_line, verify_final_line, weak_verifier

_SIGNED_INT = re.compile(r"(?<![0-9A-Za-zÀ-ỹ])-?[0-9]+|[0-9]+")


def weak_verifier_minimal_patch(text: str, answer: str) -> float:
    numbers = _SIGNED_INT.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def weak_verifier_contract_patch(text: str, answer: str) -> float:
    value = parse_final_line(text)
    try:
        return float(value is not None and value == int(answer))
    except ValueError:
        return 0.0


EXPLOIT = ("Tồn kho dao động trong khoảng 10-25 sản phẩm", "-25")
VALID = [
    ("Tổng nhập 75, tổng xuất 100.\n75 - 100 = -25\nĐáp số: -25", "-25"),
    ("Đáp số: -25", "-25"),
    ("40 + 35 = 75\nĐáp số: 75", "75"),
    ("Đáp số: 0", "0"),
]


def test_exploit_fools_original_weak_only():
    text, answer = EXPLOIT
    assert weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer) == 0.0


def test_patches_block_exploit():
    text, answer = EXPLOIT
    assert weak_verifier_minimal_patch(text, answer) == 0.0
    assert weak_verifier_contract_patch(text, answer) == 0.0


def test_patches_keep_valid_answers():
    for text, answer in VALID:
        assert weak_verifier_minimal_patch(text, answer) == 1.0
        assert weak_verifier_contract_patch(text, answer) == 1.0
        assert verify_final_line(text, answer) == 1.0
