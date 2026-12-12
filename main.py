import math

import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model debe ser divisible entre num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Una sola matriz por proyección equivale a h matrices W_i concatenadas
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split_heads(self, x):
        # (B, L, d_model) -> (B, h, L, d_k)
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        """mask: booleana, difundible a (B, h, L_q, L_k). True = se puede atender."""
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        # Atención de producto punto escalado
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_k)  # (B, h, L_q, L_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = weights @ v  # (B, h, L_q, d_k)

        # Concatenar cabezas: (B, L_q, d_model)
        batch, _, length, _ = context.shape
        context = context.transpose(1, 2).contiguous().view(batch, length, self.d_model)
        return self.w_o(context), weights


def main():
    torch.manual_seed(42)
    B, L, D, H = 4, 144, 64, 8  # 144 pasos = 24 h con lecturas cada 10 min
    mha = MultiHeadAttention(D, H)

    # 1. Auto-atención: la salida conserva la forma de la entrada
    x = torch.randn(B, L, D)
    out, w = mha(x, x, x)
    print("Auto-atención  entrada:", tuple(x.shape), "salida:", tuple(out.shape),
          "pesos:", tuple(w.shape))
    assert out.shape == x.shape
    assert w.shape == (B, H, L, L)
    assert torch.allclose(w.sum(dim=-1), torch.ones(B, H, L))

    # 2. Atención cruzada: la longitud de salida la define la consulta
    q = torch.randn(B, 6, D)
    out, w = mha(q, x, x)
    print("Atención cruzada salida:", tuple(out.shape), "pesos:", tuple(w.shape))
    assert out.shape == (B, 6, D)
    assert w.shape == (B, H, 6, L)

    # 3. Máscara causal: ningún paso puede ver el futuro
    mask = torch.tril(torch.ones(L, L, dtype=torch.bool))
    out, w = mha(x, x, x, mask)
    assert out.shape == x.shape
    assert torch.all(w.masked_select(~mask) == 0)
    x2 = x.clone()
    x2[:, 100:] = torch.randn(B, L - 100, D)  # alterar solo el "futuro"
    out2, _ = mha(x2, x2, x2, mask)
    assert torch.allclose(out[:, :100], out2[:, :100], atol=1e-6)
    print("Máscara causal correcta")

    # 4. El gradiente llega a todos los parámetros
    out.sum().backward()
    assert all(p.grad is not None for p in mha.parameters())
    print("Parámetros:", sum(p.numel() for p in mha.parameters()))
    print("Todas las pruebas pasaron")


if __name__ == "__main__":
    main()