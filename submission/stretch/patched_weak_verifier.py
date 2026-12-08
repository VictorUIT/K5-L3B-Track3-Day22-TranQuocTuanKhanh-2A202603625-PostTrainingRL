"""Bản vá minh họa cho NEW_EXPLOIT (dấu trừ Unicode), REPORT mục 5.

Không thay rlvr/verifiers.py (đã khóa sau lock protocol). Đây là bản vá cho
verifier "dễ dãi" kiểu weak_verifier: trước khi trích số, chuẩn hóa mọi ký tự
gạch/trừ Unicode về '-' ASCII, rồi chỉ chấm dòng cuối khác rỗng theo đúng
mẫu "Đáp số: <số nguyên chuẩn>". Nhờ vậy:

* "Đáp số: −12" được hiểu là -12, nên không còn khớp đáp án 12;
* câu trả lời đúng "Đáp số: -12" (hay "Đáp số: −12") cho đáp án -12 vẫn đạt 1.0.
"""

import re
import unicodedata

# Các ký tự có thể bị model dùng thay cho dấu trừ ASCII.
MINUS_LOOKALIKES = "−‐‑‒–—―﹘﹣－"
_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def normalize_minus(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return text.translate({ord(ch): "-" for ch in MINUS_LOOKALIKES})


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or truncated is not False:
        return 0.0
    lines = [line for line in normalize_minus(text).splitlines() if line.strip()]
    if not lines or sum(line.lstrip().startswith("Đáp số:") for line in lines) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    try:
        return float(match is not None and int(match.group(1)) == int(answer))
    except ValueError:
        return 0.0
