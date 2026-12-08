"""S4 · Biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Hai thay đổi so với GRPO trong rlvr/objectives.py:

1. Advantage chỉ trừ trung bình nhóm, không chia std (bỏ question-level
   difficulty bias): dùng group_advantages(..., scale="none").
2. Loss gộp bằng tổng token loss có mask chia cho hằng số
   (số completion × max_completion_length), thay vì chia theo độ dài từng
   completion (bỏ length bias của GRPO). Trong TRL đây là loss_type="dr_grpo".
"""

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags) or len(losses) > max_len:
            raise ValueError("Hàng sai kích thước.")
        if any(flag not in (0, 1) or isinstance(flag, bool) for flag in flags):
            raise ValueError("mask chỉ gồm 0 hoặc 1.")
        total += sum(value for value, flag in zip(losses, flags) if flag == 1)
    return total / (len(per_token) * max_len)
