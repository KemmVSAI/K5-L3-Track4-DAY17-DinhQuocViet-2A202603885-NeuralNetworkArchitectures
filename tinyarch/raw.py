"""Bước 1 · Mạng nơ-ron "thô": chỉ có tensor, phép nhân ma trận và autograd.

Không nn.Linear, không optimizer, không F.cross_entropy. Bạn viết ba hàm:
  TODO-1a forward()        x -> logits
  TODO-1b cross_entropy()  logits, nhãn -> một số loss
  TODO-1c sgd_step()       cập nhật trọng số bằng tay
"""
import math
import torch
import torch.nn as nn


class RawMLP(nn.Module):
    """784 -> hidden -> 10. Trọng số là tensor thường (bọc nn.Parameter chỉ để train.py đếm và lưu)."""

    def __init__(self, hidden=64):
        super().__init__()
        # Khởi tạo He: phương sai 2/fan_in, để tín hiệu không to dần hay tắt dần qua ReLU
        self.W1 = nn.Parameter(torch.randn(784, hidden) * math.sqrt(2 / 784))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(hidden, 10) * math.sqrt(2 / hidden))
        self.b2 = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        """x: (B, 1, 28, 28) -> logits (B, 10)."""
        flat = x.reshape(x.shape[0], -1)                # (B, 784): duỗi ảnh, bỏ giữ thông tin vị trí
        h = torch.relu(flat @ self.W1 + self.b1)        # lớp ẩn: (B, 784) @ (784, hidden) -> (B, hidden)
        return h @ self.W2 + self.b2                    # logits: (B, hidden) @ (hidden, 10) -> (B, 10)


def cross_entropy(logits, y):
    """Trung bình của -log p(nhãn đúng), với p = softmax(logits).
    Gợi ý: log softmax = logits - logsumexp(logits) (ổn định số hơn là exp rồi chia)."""
    # TODO-1b (cross_entropy): write your code here (see README).
    """
    log p(y|x) = logit_y - logsumexp(logits)  =>  loss = mean(logsumexp(logits) - logit_y)
    Dùng logsumexp để ổn định số: khi logits lớn (1000), exp sẽ tràn nhưng logsumexp thì không.
    """
    lse = torch.logsumexp(logits, dim=1)                # (B,): log tổng exp mọi logit
    return (lse - logits[torch.arange(logits.shape[0]), y]).mean()


@torch.no_grad()
def sgd_step(params, lr):
    """Sau loss.backward(): mỗi tham số đi ngược gradient một bước lr, rồi xoá gradient."""
    # TODO-1c (sgd_step): write your code here (see README).
    """
    SGD: w <- w - lr * grad. Cập nhật trong no_grad để không ghi vào đồ thị autograd,
    rồi xoá grad để bước backward sau không cộng dồn gradient cũ.
    """
    with torch.no_grad():
        for p in params:
            if p.grad is not None:
                p -= lr * p.grad
                p.grad = None
