#!/usr/bin/env python3
"""Makes the small Qwen4 model the release checks run on.

llama.cpp's test-llama-archs writes a qwen4exp model of a few MB with random weights, but its
vocabulary is 128 made-up tokens. The checks talk to bitty in text, so this puts the real Qwen4
tokenizer on it: the tokenizer entries of the published model (its header is enough), and a
token embedding and output head of random Q4_0 values as wide as the real vocabulary.

    make-test-model.py TINY.gguf REAL_HEADER.gguf OUT.gguf

REAL_HEADER.gguf may be only the first megabytes of the published file. Standard library only.
"""

import random
import struct
import sys

GGUF_TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGML_TYPE_Q4_0 = 2
ALIGNMENT = 32


class Reader:
    def __init__(self, data):
        self.data = data
        self.at = 0

    def take(self, fmt):
        values = struct.unpack_from("<" + fmt, self.data, self.at)
        self.at += struct.calcsize("<" + fmt)
        return values

    def string(self):
        (length,) = self.take("Q")
        text = self.data[self.at : self.at + length].decode("utf-8")
        self.at += length
        return text

    def skip_value(self, kind):
        if kind == 8:
            self.string()
        elif kind == 9:
            item, count = self.take("IQ")
            if item == 8:
                for _ in range(count):
                    self.string()
            else:
                self.at += GGUF_TYPE_SIZES[item] * count
        else:
            self.at += GGUF_TYPE_SIZES[kind]


def parse(path):
    """The entries as (key, raw bytes) in file order, the tensors, and where the data starts."""
    data = open(path, "rb").read()
    reader = Reader(data)
    if data[:4] != b"GGUF":
        raise SystemExit(f"{path} is not a GGUF file")
    reader.at = 4
    _version, tensor_count, entry_count = reader.take("IQQ")
    entries = []
    for _ in range(entry_count):
        start = reader.at
        key = reader.string()
        (kind,) = reader.take("I")
        reader.skip_value(kind)
        entries.append((key, data[start : reader.at]))
    tensors = []
    for _ in range(tensor_count):
        name = reader.string()
        (dims,) = reader.take("I")
        shape = reader.take("Q" * dims)
        kind, offset = reader.take("IQ")
        tensors.append([name, shape, kind, offset])
    data_start = -(-reader.at // ALIGNMENT) * ALIGNMENT
    return data, entries, tensors, data_start


def string_bytes(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def u32_entry(key, value):
    return string_bytes(key) + struct.pack("<II", 4, value)


def token_count(entries):
    for key, raw in entries:
        if key == "tokenizer.ggml.tokens":
            reader = Reader(raw)
            reader.string()
            reader.take("I")
            _item, count = reader.take("IQ")
            return count
    raise SystemExit("the real header has no tokenizer.ggml.tokens")


def random_q4_0(values, rng):
    """Q4_0 blocks of 32 values: an f16 scale and 16 bytes of 4-bit numbers."""
    blocks = bytearray()
    scale = struct.pack("<e", 0.02)
    for _ in range(values // 32):
        blocks += scale + rng.randbytes(16)
    return bytes(blocks)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    tiny_path, real_path, out_path = sys.argv[1:]
    tiny, tiny_entries, tiny_tensors, tiny_data_start = parse(tiny_path)
    _real, real_entries, _, _ = parse_header(real_path)
    n_vocab = token_count(real_entries)
    real = dict(real_entries)

    # the tiny model's own entries, but its vocabulary and the token ids the n-gram layer
    # watches for come from the real model
    entries = []
    for key, raw in tiny_entries:
        if key.startswith("tokenizer."):
            continue
        if key.endswith(".vocab_size"):
            entries.append((key, u32_entry(key, n_vocab)))
            continue
        if key.endswith((".ple.eos_token_id", ".ple.image_token_id")) and key in real:
            entries.append((key, real[key]))
            continue
        entries.append((key, raw))
    entries += [(key, raw) for key, raw in real_entries if key.startswith("tokenizer.")]

    rng = random.Random(7)
    pieces = []
    for name, shape, kind, offset in tiny_tensors:
        if name in ("token_embd.weight", "output.weight"):
            width = shape[0]
            pieces.append((name, (width, n_vocab), GGML_TYPE_Q4_0, random_q4_0(width * n_vocab, rng)))
            continue
        # a tensor ends where the next one starts
        ends = sorted(o for *_, o in tiny_tensors if o > offset)
        end = tiny_data_start + ends[0] if ends else len(tiny)
        pieces.append((name, shape, kind, tiny[tiny_data_start + offset : end]))

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(pieces), len(entries))
    for _, raw in entries:
        header += raw
    offset = 0
    offsets = []
    for name, shape, kind, data in pieces:
        offset = -(-offset // ALIGNMENT) * ALIGNMENT
        offsets.append(offset)
        header += string_bytes(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *shape)
        header += struct.pack("<IQ", kind, offset)
        offset += len(data)
    header += bytes(-len(header) % ALIGNMENT)
    with open(out_path, "wb") as out:
        out.write(header)
        written = 0
        for (_, _, _, data), at in zip(pieces, offsets):
            out.write(bytes(at - written))
            out.write(data)
            written = at + len(data)
    print(f"{out_path}: {len(pieces)} tensors, vocabulary of {n_vocab} tokens, {len(header) + written} bytes")


def parse_header(path):
    """Like parse, for a file that may stop after its header."""
    data = open(path, "rb").read()
    reader = Reader(data)
    reader.at = 4
    _version, _tensor_count, entry_count = reader.take("IQQ")
    entries = []
    for _ in range(entry_count):
        start = reader.at
        key = reader.string()
        (kind,) = reader.take("I")
        reader.skip_value(kind)
        entries.append((key, data[start : reader.at]))
    return data, entries, None, None


if __name__ == "__main__":
    main()
