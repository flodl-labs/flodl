"""The two ways PyTorch writes self-attention, for the transformer rows.

`nn.MultiheadAttention` is the module most code uses. It reorders the
packed query/key/value projection into a contiguous copy and moves to a
sequence-first layout around the attention kernel, copying again after
it. Calling `F.scaled_dot_product_attention` on the projections directly
skips both copies and is the faster way; it is also what flodl's
`MultiheadAttention` does. Each transformer row runs both and reports
the faster, as the mask rows do with their two.
"""

import torch.nn as nn
import torch.nn.functional as F

ARMS = ("nn.MultiheadAttention", "direct attention")


class ModuleAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x):
        # The default (averaged weights returned) times faster here than
        # need_weights=False.
        return self.attn(x, x, x)[0]


class DirectAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.in_proj = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.heads = heads

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (p.reshape(b, t, self.heads, d // self.heads).transpose(1, 2)
                   for p in self.in_proj(x).chunk(3, dim=-1))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(b, t, d))


def self_attention(arm, dim, heads):
    return (ModuleAttention if arm == ARMS[0] else DirectAttention)(dim, heads)
