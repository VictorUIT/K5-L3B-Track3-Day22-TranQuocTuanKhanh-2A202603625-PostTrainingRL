"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_DIGITS = "0123456789"
_SPACES = " \t\n\r\f\v"


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tokenize(expr: str) -> list[tuple[str, int]]:
    """Return (token, start offset) pairs; literals are ASCII digit runs."""
    tokens, i = [], 0
    while i < len(expr):
        ch = expr[i]
        if ch in _SPACES:
            i += 1
        elif ch in _DIGITS:
            j = i
            while j < len(expr) and expr[j] in _DIGITS:
                j += 1
            tokens.append((expr[i:j], i))
            i = j
        elif ch in "+-*()":
            tokens.append((ch, i))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


class _Parser:
    """Recursive-descent parser: leaves are ints, nodes are (op, left, right).

    expression := term (("+" | "-") term)*      (left-associative)
    term       := factor ("*" factor)*          (left-associative)
    factor     := literal | "-" literal | "(" expression ")"
    """

    def __init__(self, expr: str):
        self.tokens = _tokenize(expr)
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, int]:
        if self.pos >= len(self.tokens):
            raise ValueError("Biểu thức kết thúc sớm.")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        tree = self.expression()
        if self.pos != len(self.tokens):
            raise ValueError(f"Thừa token: {self.peek()!r}")
        return tree

    def expression(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op, _ = self.take()
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek() == "*":
            self.take()
            node = ("*", node, self.factor())
        return node

    def factor(self):
        token, start = self.take()
        if token == "(":
            node = self.expression()
            if self.take()[0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            return node
        if token == "-":
            literal, literal_start = self.take()
            if literal[0] not in _DIGITS or literal_start != start + 1:
                raise ValueError("Dấu âm một ngôi phải đứng liền trước literal số.")
            return -int(literal)
        if token[0] in _DIGITS:
            return int(token)
        raise ValueError(f"Token không mong đợi: {token!r}")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in ("+", "*") and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(expr).parse())


def _non_empty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _validate_task(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi bài phải là dict.")
    if not _non_empty_str(row.get("id")) or not _non_empty_str(row.get("family")):
        raise ValueError("Bài cần id và family là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError(f"expr phải là str: {row.get('id')}")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(
            isinstance(message, dict) and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str) for message in prompt):
        raise ValueError(f"prompt phải là danh sách message: {row['id']}")
    if row.get("split") not in _SPLITS:
        raise ValueError(f"split không hợp lệ: {row['id']}")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if isinstance(heldout_families, str):
        raise ValueError("heldout_families phải là tập tên họ, không phải một chuỗi.")
    try:
        heldout = set(heldout_families)
    except TypeError as error:
        raise ValueError("heldout_families phải là tập tên họ.") from error
    if not all(_non_empty_str(family) for family in heldout):
        raise ValueError("Tên họ held-out phải là str khác rỗng.")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách bài.")

    prepared = []
    for row in rows:
        _validate_task(row)
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ không thuộc held-out phải ở train_pool hoặc dev: {row['id']}")
        fingerprint = expr_fingerprint(row["expr"])
        try:
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
            digest = prompt_hash(row["prompt"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Bài không tuần tự hóa được JSON: {row['id']}") from error
        prepared.append(((row["id"], _SPLIT_PRIORITY[row["split"]], canonical),
                         target, digest, fingerprint, row))

    prepared.sort(key=lambda item: item[0])
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    splits = {name: [] for name in _SPLITS}
    for (task_id, _, _), target, digest, fingerprint, row in prepared:
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        splits[target].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if p in (0, 1) or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrate_table(passrates) -> dict[str, dict]:
    """Validate calibration rows and index them by id."""
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dòng.")
    table = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if not _non_empty_str(row.get("id")) or not _non_empty_str(row.get("family")):
            raise ValueError("Dòng passrate cần id và family là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int từ 0 đến 8: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")
        if row["id"] in table:
            raise ValueError(f"ID trùng: {row['id']}")
        table[row["id"]] = row
    return table


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("lo và hi phải là int với 0 ≤ lo ≤ hi ≤ 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    table = _passrate_table(passrates)
    eligible = sorted((row for row in table.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in queues}
    selected: list[str] = []
    while len(selected) < n:
        for family in sorted(queues):
            if len(selected) == n:
                break
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    table = _passrate_table(passrates)
    if isinstance(ids, str) or not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách ID.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp.")
    missing = [task_id for task_id in ids if task_id not in table]
    if missing:
        raise ValueError(f"ID không có trong passrates: {missing[:3]}")
    if not ids:
        return 0.0
    return math.fsum(zero_std_prob(table[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
