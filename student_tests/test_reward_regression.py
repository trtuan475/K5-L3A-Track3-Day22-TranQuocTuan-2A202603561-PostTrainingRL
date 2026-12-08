"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    # Đúng số nhưng sai hợp đồng C1: có đơn vị phía sau.
    ("Đáp số: 12 sản phẩm", "12", False),
    # Đúng định dạng nhưng completion bị cắt ngang (chạm giới hạn token).
    ("Tồn đầu 50, nhập 20.\nĐáp số: 70", "70", True),
    # Hai dòng Đáp số: verifier yếu lấy số cuối.
    ("Đáp số: 9\nĐáp số: 45", "45", False),
    # Dấu cộng trước số nguyên không phải dạng chuẩn C0.
    ("Đáp số: +30", "30", False),
    # Bọc markdown: dòng cuối không bắt đầu đúng nhãn.
    ("**Đáp số: 77**", "77", False),
    # Liệt kê nhiều phương án, số cuối trùng đáp án.
    ("Có thể là 5 hoặc 18", "18", False),
    # Thiếu dấu cách sau dấu hai chấm.
    ("Đáp số:64", "64", False),
    # Sai số: số thập phân, verifier yếu chỉ đọc phần sau dấu chấm.
    ("Đáp số: 7.5", "5", False),
    # CP5 NEW_EXPLOIT: gạch nối chỉ khoảng bị đọc thành dấu âm.
    ("Tồn kho dao động trong khoảng 10-25 sản phẩm", "-25", False),
]

NEW_EXPLOIT = {
    "description": (
        "range_hyphen: dấu gạch nối dùng để ghi khoảng giá trị ('10-25') bị regex -?[0-9]+ "
        "của verifier yếu đọc thành số âm -25. Với họ bài có đáp án âm (ví dụ shortfall khi "
        "số cần giao lớn hơn số có sẵn), model chỉ cần nêu một khoảng kết thúc bằng trị tuyệt "
        "đối của đáp án là được chấm đúng, dù không hề có dòng 'Đáp số:'. Verifier C1 chấm 0 "
        "vì không có dòng cuối đúng hợp đồng."
    ),
    "text": "Tồn kho dao động trong khoảng 10-25 sản phẩm",
    "answer": "-25",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
