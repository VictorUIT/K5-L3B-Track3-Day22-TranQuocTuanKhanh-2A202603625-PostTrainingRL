"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: cả completion (sau khi bỏ whitespace hai đầu) là đúng một JSON object
có đúng một khóa "net_quantity", giá trị là số nguyên JSON (không phải bool,
không phải số thực như 12.0, không phải chuỗi "12"). Khóa trùng, NaN/Infinity,
dữ liệu thừa hoặc completion bị cắt đều nhận 0.0.
"""

import json


class _DuplicateKey(ValueError):
    pass


def _reject_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey("Khóa JSON bị trùng.")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng JSON không hợp lệ: {name}")


def parse_net_quantity(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_reject_duplicates,
                           parse_constant=_reject_constant)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"net_quantity"}:
        return None
    quantity = value["net_quantity"]
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if type(truncated) is not bool or truncated or not isinstance(answer, str):
        return 0.0
    try:
        expected = int(answer)
    except ValueError:
        return 0.0
    if str(expected) != answer:
        return 0.0
    quantity = parse_net_quantity(text)
    return 1.0 if quantity is not None and quantity == expected else 0.0
