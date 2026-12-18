"""Roundtrip and hand checks for oracle.pack. Run from the repo root:  python -m oracle.test_pack
(or python -m tests.oracle.test_pack, if that is where you keep it)"""
import numpy as np
import torch

from oracle.pack import pack

SLOT_TO_OFFSET = [0, 2, 4, 6, 1, 3, 5, 7]   # from CONTRACT.md: lowest bits first


def unpack(packed, K, N):
    """Written from the contract only, not from pack(): bytes -> codes [K, N]."""
    b = packed.numpy() if hasattr(packed, "numpy") else np.asarray(packed)
    assert b.dtype == np.uint8 and b.size == K * N // 2, "packed must be uint8 with K*N/2 bytes"
    P = K // 32
    # byte index = 16*(p*N + c) + 4*w + j  ->  little-endian 32-bit words, index (p*N + c)*4 + w
    words = b.view("<u4").reshape(P, N, 4)
    codes = np.full((K, N), -1, dtype=np.int16)
    for p in range(P):
        for w in range(4):
            for s in range(8):
                k = 32 * p + 8 * w + SLOT_TO_OFFSET[s]
                codes[k, :] = (words[p, :, w] >> (4 * s)) & 0xF
    return codes


def test_hand_case():
    # one column, one piece: codes 0..15 repeated. Word 0 holds k = 0..7 = 0..7.
    # slots (lowest first) hold k offsets 0 2 4 6 1 3 5 7 -> codes 0 2 4 6 1 3 5 7
    # word = 0x75316420, stored little-endian: bytes 20 64 31 75
    codes = (torch.arange(32) % 16).to(torch.int16).reshape(32, 1)
    out = pack(codes)
    assert out.numel() == 16, f"expected 16 bytes, got {out.numel()}"
    got = [int(x) for x in out[0:4]]
    assert got == [0x20, 0x64, 0x31, 0x75], f"first word bytes are {[hex(x) for x in got]}"
    print("hand case: ok")


def test_roundtrip(K, N, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (K, N), generator=g, dtype=torch.int16)
    out = pack(codes)
    assert out.dtype == torch.uint8 and out.numel() == K * N // 2, f"bad output {out.dtype} {out.numel()}"
    back = unpack(out, K, N)
    assert (back == codes.numpy()).all(), f"roundtrip failed for K={K}, N={N}: {(back != codes.numpy()).sum()} codes differ"
    print(f"roundtrip K={K} N={N}: ok")


if __name__ == "__main__":
    test_hand_case()
    test_roundtrip(32, 1)
    test_roundtrip(64, 3)
    test_roundtrip(256, 8)
    test_roundtrip(4096, 4)
    print("all pack checks passed")