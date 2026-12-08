"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _check_fields(row, str_fields, bool_fields) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in str_fields:
        if not isinstance(row.get(key), str):
            raise ValueError(f"{key} phải là str.")
    for key in bool_fields:
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    for row in rows:
        _check_fields(row, ("text", "answer"), ("label", "truncated"))
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict = sum(1 for row in negatives
                 if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    deltas: dict[str, list[float]] = {}
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("Mỗi dòng cần checkpoint kiểu str.")
        if not isinstance(row.get("greedy"), bool):
            raise ValueError("greedy phải là bool.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        _check_fields(row, ("family", "id", "text", "answer"), ("truncated",))
        sample_idx = row.get("sample_idx")
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise ValueError("sample_idx phải là int.")
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID thuộc nhiều họ: {task_id}")
        if (task_id, sample_idx) in seen:
            raise ValueError(f"Lặp cặp ID và sample_idx: {task_id}/{sample_idx}")
        seen.add((task_id, sample_idx))
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        deltas.setdefault(task_id, []).append(delta)
    by_family: dict[str, list[float]] = {}
    for task_id in sorted(deltas):
        values = deltas[task_id]
        by_family.setdefault(family_of[task_id], []).append(sum(values) / len(values))
    return {family: sum(values) / len(values) for family, values in sorted(by_family.items())}
