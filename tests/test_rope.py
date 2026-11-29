import torch

from model import apply_rotary_emb, precompute_freqs_cis

D = 8  # dim_head
T = 12  # time steps
H = 3  # heads


def reference_rope(x):
    """Explicit RoPE along time for x of shape (B, H, T, D), half-split pairing."""
    half = x.size(-1) // 2
    inv_freq = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
    out = torch.empty_like(x)
    for t in range(x.size(2)):
        ang = t * inv_freq
        cos, sin = torch.cos(ang), torch.sin(ang)
        x1, x2 = x[:, :, t, :half], x[:, :, t, half:]
        out[:, :, t, :half] = x1 * cos - x2 * sin
        out[:, :, t, half:] = x1 * sin + x2 * cos
    return out


def test_matches_explicit_time_rotation():
    torch.manual_seed(0)
    x = torch.randn(2, H, T, D)
    freqs = precompute_freqs_cis(T, D)
    torch.testing.assert_close(apply_rotary_emb(x, freqs), reference_rope(x), rtol=1e-5, atol=1e-5)


def test_rotation_depends_on_time_not_head():
    torch.manual_seed(0)
    v = torch.randn(D)
    x = v.expand(1, H, T, D).clone()  # identical vector at every head and time step
    out = apply_rotary_emb(x, precompute_freqs_cis(T, D))

    # same rotation for every head
    for h in range(1, H):
        torch.testing.assert_close(out[:, h], out[:, 0])
    # position 0 is identity, later positions are rotated
    torch.testing.assert_close(out[0, 0, 0], v)
    for t in range(1, T):
        assert not torch.allclose(out[0, 0, t], v, atol=1e-4), f"time step {t} not rotated"
    # rotation preserves norm
    torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1))


def test_relative_position_property():
    """<R_m q, R_n k> depends only on (m - n)."""
    torch.manual_seed(0)
    q, k = torch.randn(D), torch.randn(D)
    freqs = precompute_freqs_cis(T, D)
    rq = apply_rotary_emb(q.expand(1, 1, T, D).clone(), freqs)[0, 0]
    rk = apply_rotary_emb(k.expand(1, 1, T, D).clone(), freqs)[0, 0]
    scores = rq @ rk.T  # (T, T)

    for m in range(T):
        for n in range(T):
            for s in range(1, T - max(m, n)):
                torch.testing.assert_close(scores[m + s, n + s], scores[m, n], rtol=1e-4, atol=1e-4)
    # non-trivial: scores must actually vary with relative offset
    assert not torch.allclose(scores[0], scores[0, 0].expand(T), atol=1e-3)
