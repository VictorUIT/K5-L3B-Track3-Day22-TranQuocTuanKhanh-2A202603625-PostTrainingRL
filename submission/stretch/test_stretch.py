"""Test cho bản vá exploit (REPORT mục 5), S3 và S4.

Chạy: .venv/Scripts/python -m pytest submission/stretch -q   (từ gốc repo)
"""

import pytest

from rlvr.objectives import aggregate_loss
from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss
from submission.stretch.json_verifier import verify_json
from submission.stretch.patched_weak_verifier import patched_verifier

pytestmark = pytest.mark.stretch


# ---------- Bản vá NEW_EXPLOIT ----------

def test_patch_blocks_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_verifier(text, answer, NEW_EXPLOIT["truncated"]) == 0.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_patch_blocks_all_negative_cases(text, answer, truncated):
    assert patched_verifier(text, answer, truncated) == 0.0


@pytest.mark.parametrize("text,answer", [
    ("45 - 57 = -12\nĐáp số: -12", "-12"),
    ("45 - 57 = −12\nĐáp số: −12", "-12"),   # dấu trừ Unicode, đáp án âm đúng
    ("Tính 7 + 5.\nĐáp số: 12\n\n", "12"),
    ("Đáp số: 0", "0"),
])
def test_patch_keeps_correct_answers(text, answer):
    assert patched_verifier(text, answer) == 1.0


# ---------- S3 · JSON verifier ----------

@pytest.mark.parametrize("text,answer,expected", [
    ('{"net_quantity": 135}', "135", 1.0),
    ('  {"net_quantity": -24}\n', "-24", 1.0),
    ('{"net_quantity": 135, "net_quantity": 135}', "135", 0.0),   # khóa trùng
    ('{"net_quantity": 1, "net_quantity": 135}', "135", 0.0),     # khóa trùng, giá trị sau đúng
    ('{"net_quantity": true}', "1", 0.0),                         # bool
    ('{"net_quantity": false}', "0", 0.0),                        # bool
    ('{"net_quantity": 136}', "135", 0.0),                        # giá trị sai
    ('{"net_quantity": "135"}', "135", 0.0),                      # chuỗi
    ('{"net_quantity": 135.0}', "135", 0.0),                      # số thực
    ('{"net_quantity": NaN}', "0", 0.0),
    ('{"net_quantity": 135, "unit": "sp"}', "135", 0.0),          # khóa thừa
    ('[{"net_quantity": 135}]', "135", 0.0),
    ('{"net_quantity": 135} thêm chữ', "135", 0.0),
    ('{"net_quantity": 135', "135", 0.0),                         # JSON hỏng
])
def test_json_verifier(text, answer, expected):
    assert verify_json(text, answer) == expected


def test_json_verifier_truncated():
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0


# ---------- S4 · Dr. GRPO, ví dụ tính tay ----------

def test_dr_grpo_advantage_hand_example():
    # Nhóm [1, 0, 0, 1]: mean = 0.5, Dr. GRPO không chia std -> ±0.5
    # (GRPO chia std mẫu 0.5774 + 1e-4 -> ±0.8659).
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    # Nhóm dễ [1, 1, 1, 0]: mean = 0.75 -> [0.25, 0.25, 0.25, -0.75]; không bị khuếch đại bởi std nhỏ.
    assert dr_grpo_advantages([1, 1, 1, 0], 4) == [0.25, 0.25, 0.25, -0.75]


def test_dr_grpo_loss_hand_example():
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    # Tổng token giữ lại = -1 + 3 = 2; chia 2 completion × max_len 4 = 8 -> 0.25.
    assert dr_grpo_loss(tokens, mask, 4) == 0.25
    # So với hai cách gộp ở CP2 trên cùng dữ liệu:
    assert aggregate_loss(tokens, mask, "grpo") == 0.0   # (-1/1 + 3/3) / 2
    assert aggregate_loss(tokens, mask, "dapo") == 0.5   # 2 / 4 token


def test_dr_grpo_has_no_length_bias():
    # Hai completion sai cùng advantage âm, token loss = +1 mỗi token, độ dài 2 và 8.
    short, long = [[1.0] * 2], [[1.0] * 8]
    # GRPO: cả hai có loss 1.0 -> mỗi token của câu dài bị phạt ít hơn 4 lần.
    assert aggregate_loss(short, [[1] * 2], "grpo") == aggregate_loss(long, [[1] * 8], "grpo") == 1.0
    # Dr. GRPO: loss tỷ lệ với số token -> câu sai dài bị phạt tổng nhiều hơn 4 lần.
    assert dr_grpo_loss(long, [[1] * 8], 8) == 4 * dr_grpo_loss(short, [[1] * 2], 8)
