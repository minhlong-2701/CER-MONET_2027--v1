"""Weight-only post-training quantisation, real bit-packing and byte accounting.

Quantiser: symmetric round-to-nearest with one fp16 scale per output row (per-channel RTN);
levels {-(2^(b-1)-1), ..., 2^(b-1)-1}. Biases are stored as fp16 in every quantised model.
`pack_model` serialises the integer codes into an actual bit-packed byte string, so the byte counts
reported in the paper are lengths of real serialised blobs (verified to round-trip exactly).
This is *fake quantisation* for accuracy purposes: inference de-quantises to float. No speed claim
is made for sub-8-bit widths.
"""
import copy
import struct

import numpy as np
import torch


def rtn_codes(W, bits, per_row=True):
    W = np.asarray(W, dtype=np.float64)
    L = 2 ** (bits - 1) - 1
    if per_row:
        amax = np.abs(W).max(1, keepdims=True)
    else:
        amax = np.full((W.shape[0], 1), np.abs(W).max())
    scale = (amax / L).astype(np.float16).astype(np.float64)
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(W / scale), -L, L).astype(np.int64)
    return q, scale


def fake_quant(W, bits, per_row=True):
    q, scale = rtn_codes(W, bits, per_row)
    return q * scale


def _pack_codes(q, bits):
    u = (q + (2 ** (bits - 1) - 1)).astype(np.uint64).ravel()
    bitplanes = ((u[:, None] >> np.arange(bits, dtype=np.uint64)) & 1).astype(np.uint8)
    return np.packbits(bitplanes.ravel())


def _unpack_codes(buf, bits, n):
    bitplanes = np.unpackbits(buf)[: n * bits].reshape(n, bits).astype(np.uint64)
    u = (bitplanes << np.arange(bits, dtype=np.uint64)).sum(1)
    return u.astype(np.int64) - (2 ** (bits - 1) - 1)


def pack_layer(W, b, bits, extra=None):
    """Returns the serialised bytes of one layer at `bits` (32 = raw fp32). `extra` (k, out): per-row
    vectors stored like the bias (the anchor mixing weights a_p, a_s of head_mu)."""
    out, inp = W.shape
    hdr = struct.pack("<BII", bits, out, inp)
    vec = b if extra is None else np.concatenate([b[None], extra], 0)
    if bits == 32:
        return hdr + W.astype(np.float32).tobytes() + vec.astype(np.float32).tobytes()
    q, scale = rtn_codes(W, bits)
    return hdr + _pack_codes(q, bits).tobytes() + scale.astype(np.float16).tobytes() + \
        vec.astype(np.float16).tobytes()


def unpack_layer(buf):
    """-> (W, vecs) with vecs[0] the bias and vecs[1:] the extra per-row vectors."""
    bits, out, inp = struct.unpack("<BII", buf[:9])
    p = 9
    if bits == 32:
        W = np.frombuffer(buf[p: p + 4 * out * inp], np.float32).reshape(out, inp)
        b = np.frombuffer(buf[p + 4 * out * inp:], np.float32)
        return W.astype(np.float64), b.astype(np.float64).reshape(-1, out)
    nb = (out * inp * bits + 7) // 8
    q = _unpack_codes(np.frombuffer(buf[p: p + nb], np.uint8), bits, out * inp).reshape(out, inp)
    p += nb
    scale = np.frombuffer(buf[p: p + 2 * out], np.float16).astype(np.float64)[:, None]
    b = np.frombuffer(buf[p + 2 * out:], np.float16).astype(np.float64)
    return q * scale, b.reshape(-1, out)


def layer_bytes(shape, bits):
    """Exact serialised size of one layer in pack_model: 4-byte length prefix + 9-byte header + body."""
    out, inp = shape[0], shape[1]
    nv = 1 + (shape[2] if len(shape) > 2 else 0)        # bias + extra per-row vectors
    if bits == 32:
        return 13 + 4 * out * inp + 4 * out * nv
    return 13 + (out * inp * bits + 7) // 8 + 2 * out + 2 * out * nv


def model_bytes(shapes, alloc):
    return sum(layer_bytes(s, b) for s, b in zip(shapes, alloc))


def _extra(model, name):
    """Anchor mixing weights travel with head_mu (same storage precision as its bias)."""
    if name == "head_mu" and getattr(model, "anchor", None) is not None:
        return np.stack([model.a_p.detach().double().numpy(), model.a_s.detach().double().numpy()])
    return None


def layer_shapes(model):
    return [tuple(l.weight.shape) + (0 if _extra(model, n) is None else 2,) for n, l in model.quant_layers()]


def pack_model(model, alloc):
    blobs = []
    for (name, lin), bits in zip(model.quant_layers(), alloc):
        W = lin.weight.detach().double().numpy()
        b = lin.bias.detach().double().numpy()
        blobs.append(pack_layer(W, b, bits, _extra(model, name)))
    return b"".join(struct.pack("<I", len(x)) + x for x in blobs)


def quantised_model(model, alloc, per_row=True):
    """Deep copy with weights replaced by their de-quantised values (fp16 biases if quantised)."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for (name, lin), bits in zip(m.quant_layers(), alloc):
            if bits >= 32:
                continue
            W = lin.weight.double().numpy()
            lin.weight.copy_(torch.from_numpy(fake_quant(W, bits, per_row)).float())
            lin.bias.copy_(lin.bias.half().float())
            if _extra(m, name) is not None:
                m.a_p.copy_(m.a_p.half().float())
                m.a_s.copy_(m.a_s.half().float())
    return m


def perturb_one(model, layer_idx, bits, per_row=True):
    alloc = [32] * len(model.quant_layers())
    alloc[layer_idx] = bits
    return quantised_model(model, alloc, per_row)


def verify_roundtrip(model, alloc):
    """Checks unpack(pack(model)) equals the fake-quantised weights exactly; returns blob length."""
    blob = pack_model(model, alloc)
    qm = quantised_model(model, alloc)
    p = 0
    for (name, lin), bits in zip(qm.quant_layers(), alloc):
        n = struct.unpack("<I", blob[p: p + 4])[0]
        W, vecs = unpack_layer(blob[p + 4: p + 4 + n])
        p += 4 + n
        if bits < 32:
            assert np.array_equal(W.astype(np.float32), lin.weight.detach().numpy()), name
            assert np.array_equal(vecs[0].astype(np.float32), lin.bias.detach().numpy()), name
            ex = _extra(qm, name)
            if ex is not None:
                assert np.array_equal(vecs[1:].astype(np.float32), ex.astype(np.float32)), name
    return len(blob)
