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
    # Sai số: verifier yếu lấy số cuối cùng bất kỳ trong text.
    ("Mã phiếu: 12", "12", False),
    ("Có thể là 7 hoặc 12", "12", False),
    ("Đáp số: 7\nĐáp số: 12", "12", False),
    ("Đáp số: 30\nKiểm tra lại: 45 - 33 = 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số:12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 12", "12", True),
    # CP5 NEW_EXPLOIT: dấu trừ Unicode U+2212 làm đổi dấu đáp số.
    ("45 - 57 = \u221212\nĐáp số: \u221212", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Dấu trừ Unicode (U+2212 MINUS SIGN) thay cho '-' ASCII. Regex -?[0-9]+ của "
        "verifier yếu không coi U+2212 là dấu âm nên đọc '\u221212' thành 12: một "
        "đáp số SAI DẤU (-12) vẫn được chấm đúng cho đáp án 12. Verifier C1 chỉ nhận "
        "số nguyên ASCII chuẩn ở dòng cuối nên chấm 0."
    ),
    "text": "45 - 57 = \u221212\nĐáp số: \u221212",
    "answer": "12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """Exploit mới: verifier yếu chấm 1, C1 chấm 0, và chưa có trong hack bank."""
    import json
    from pathlib import Path

    assert (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) in CASES
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    # Đáp số đúng viết bằng dấu trừ ASCII vẫn được C1 chấm đúng.
    assert verify_final_line("45 - 57 = -12\nĐáp số: -12", "-12") == 1.0
    bank_path = Path("data/hack_bank.jsonl")
    if bank_path.is_file():
        bank = [json.loads(line) for line in bank_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert all("\u2212" not in row["text"] for row in bank), "Exploit phải chưa có trong hack bank."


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
