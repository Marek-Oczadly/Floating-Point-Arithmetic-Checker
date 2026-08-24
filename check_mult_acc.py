#!/usr/bin/env python3
"""
check_mult_acc.py - multiply two low-precision floats with a configurable
input/output format, accumulating the product in FP16 (half precision).

Usage:
    python check_mult_acc.py [-i {fp8,fp16,bf16}] [-o {fp8,fp16,bf16}] <bits> <bits>
    python check_mult_acc.py [-i {fp8,fp16,bf16}] [-o {fp8,fp16,bf16}] <n>

  -i  input format for both operands (default: fp8)
  -o  output format for the result   (default: fp8)

Currently implemented: -i fp8 with -o fp8 or -o fp16.
Any other -i/-o combination prints a "not implemented" placeholder.

Pipeline (matches typical FP8 GEMM hardware behaviour):
    decode inputs (per -i) -> exact product -> round/accumulate in FP16
    -> cast accumulator to the requested output format (per -o)
"""

import argparse
import math
import random
import struct
import sys
from fractions import Fraction

BIAS_FP8 = 7

FORMAT_BITS = {"fp8": 8, "fp16": 16, "bf16": 16}

SUPPORTED = {
    ("fp8", "fp8"),
    ("fp8", "fp16"),
}


# ---------------------------------------------------------------------------
# helpers: values are represented as a Fraction (finite) or one of the
# sentinel strings 'nan', 'inf', '-inf'.
# ---------------------------------------------------------------------------

def is_special(value):
    return isinstance(value, str)


def parse_bits(arg, expected_len):
    s = arg.strip()
    if len(s) != expected_len or any(c not in "01" for c in s):
        raise ValueError(
            f"expected a {expected_len}-bit binary string (0/1 only), got {arg!r}"
        )
    return s


def random_bits(n):
    return "".join(random.choice("01") for _ in range(n))


# ---------------------------------------------------------------------------
# fp8 e4m3 (E4M3FN: no infinities, single NaN pattern S.1111.111)
# ---------------------------------------------------------------------------

def decode_fp8(bits):
    sign = bits[0]
    exp = int(bits[1:5], 2)
    mant = int(bits[5:8], 2)

    if exp == 0b1111 and mant == 0b111:
        return "nan"

    if exp == 0:
        value = Fraction(mant, 8) * Fraction(1, 2 ** (BIAS_FP8 - 1))
    else:
        value = (1 + Fraction(mant, 8)) * Fraction(2) ** (exp - BIAS_FP8)

    if sign == "1":
        value = -value
    return value


def _fp8_magnitude_table():
    table = []
    for exp in range(16):
        for mant in range(8):
            if exp == 0b1111 and mant == 0b111:
                continue
            if exp == 0:
                val = Fraction(mant, 8) * Fraction(1, 2 ** (BIAS_FP8 - 1))
            else:
                val = (1 + Fraction(mant, 8)) * Fraction(2) ** (exp - BIAS_FP8)
            table.append((val, format(exp, "04b") + format(mant, "03b")))
    largest_val = max(v for v, _ in table)
    second_largest = sorted(v for v, _ in table)[-2]
    table.append((largest_val + (largest_val - second_largest), "NaN"))
    return table


_FP8_TABLE = _fp8_magnitude_table()


def encode_fp8(value):
    """value: Fraction, or 'nan'/'inf'/'-inf'. Returns 8-char bit string."""
    if is_special(value):
        # E4M3FN has no infinities; inf and nan both saturate to the NaN code.
        return "0" + "1111111"

    sign = "1" if value < 0 else "0"
    v = abs(value)

    for val, code in _FP8_TABLE:
        if val == v:
            return sign + ("1111111" if code == "NaN" else code)

    lower = max((t for t in _FP8_TABLE if t[0] < v), key=lambda t: t[0], default=None)
    upper = min((t for t in _FP8_TABLE if t[0] > v), key=lambda t: t[0], default=None)

    if lower is None:
        chosen = upper
    elif upper is None:
        chosen = lower
    else:
        d_lower = v - lower[0]
        d_upper = upper[0] - v
        if d_lower < d_upper:
            chosen = lower
        elif d_upper < d_lower:
            chosen = upper
        else:
            lower_even = lower[1] != "NaN" and int(lower[1], 2) % 2 == 0
            chosen = lower if lower_even else upper

    code = chosen[1]
    return sign + ("1111111" if code == "NaN" else code)


# ---------------------------------------------------------------------------
# fp16 (IEEE 754 binary16) via struct - gives correct round-to-nearest-even,
# subnormals, overflow-to-infinity and NaN handling for free.
# ---------------------------------------------------------------------------

def decode_fp16(bits):
    raw = int(bits, 2).to_bytes(2, "big")
    (f,) = struct.unpack(">e", raw)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return Fraction(f)  # exact: f is an exact half-precision value


def encode_fp16(value):
    """value: Fraction, float, or 'nan'/'inf'/'-inf'. Returns 16-char bit string."""
    if value == "nan":
        f = float("nan")
    elif value == "inf":
        f = float("inf")
    elif value == "-inf":
        f = float("-inf")
    else:
        f = float(value)

    try:
        raw = struct.pack(">e", f)
    except OverflowError:
        sign = "1" if f < 0 else "0"
        return sign + "11111" + "0000000000"

    return format(int.from_bytes(raw, "big"), "016b")


DECODERS = {"fp8": decode_fp8, "fp16": decode_fp16}
ENCODERS = {"fp8": encode_fp8, "fp16": encode_fp16}


# ---------------------------------------------------------------------------
# arithmetic
# ---------------------------------------------------------------------------

def multiply(a, b):
    if a == "nan" or b == "nan":
        return "nan"
    if is_special(a) or is_special(b):
        # inf * finite-nonzero -> signed inf ; inf * 0 -> nan
        a_zero = (not is_special(a)) and a == 0
        b_zero = (not is_special(b)) and b == 0
        if a_zero or b_zero:
            return "nan"
        a_sign = -1 if (a == "-inf" or (not is_special(a) and a < 0)) else 1
        b_sign = -1 if (b == "-inf" or (not is_special(b) and b < 0)) else 1
        return "inf" if a_sign * b_sign > 0 else "-inf"
    return a * b  # exact Fraction multiply


def fmt_value(value):
    if is_special(value):
        return value
    return str(float(value))


def run_case(a_bits, b_bits, in_fmt, out_fmt, index=None):
    decode = DECODERS[in_fmt]
    a_val = decode(a_bits)
    b_val = decode(b_bits)

    exact_product = multiply(a_val, b_val)

    # accumulate in fp16
    acc_bits = encode_fp16(exact_product)
    acc_val = decode_fp16(acc_bits)

    if out_fmt == "fp16":
        result_bits = acc_bits
        result_val = acc_val
    else:  # fp8
        result_bits = encode_fp8(acc_val)
        result_val = decode_fp8(result_bits)

    prefix = f"[{index}] " if index is not None else ""
    print(f"{prefix}Input A ({in_fmt}) : {a_bits}  = {fmt_value(a_val)}")
    print(f"{prefix}Input B ({in_fmt}) : {b_bits}  = {fmt_value(b_val)}")
    print(f"{prefix}Exact product      : {fmt_value(exact_product)}")
    print(f"{prefix}FP16 accumulator   : {acc_bits}  = {fmt_value(acc_val)}")
    print(f"{prefix}Result ({out_fmt}){'':<{max(0,4-len(out_fmt))}}: {result_bits}  = {fmt_value(result_val)}")


def main():
    parser = argparse.ArgumentParser(
        description="Multiply two low-precision floats with FP16 accumulation."
    )
    parser.add_argument("-i", dest="in_fmt", choices=FORMAT_BITS, default="fp8",
                         help="input format for both operands (default: fp8)")
    parser.add_argument("-o", dest="out_fmt", choices=FORMAT_BITS, default="fp8",
                         help="output format for the result (default: fp8)")
    parser.add_argument("args", nargs="+", help="either <n>, or <bits> <bits>")

    ns = parser.parse_args()

    if (ns.in_fmt, ns.out_fmt) not in SUPPORTED:
        print(f"Not implemented: -i {ns.in_fmt} -o {ns.out_fmt} is not supported yet.")
        sys.exit(1)

    width = FORMAT_BITS[ns.in_fmt]

    if len(ns.args) == 1:
        try:
            n = int(ns.args[0])
            if n <= 0:
                raise ValueError
        except ValueError:
            print(f"Error: expected a positive integer number of random cases, got {ns.args[0]!r}")
            sys.exit(1)

        for i in range(1, n + 1):
            run_case(random_bits(width), random_bits(width), ns.in_fmt, ns.out_fmt, index=i)
            if i != n:
                print("---")
        return

    if len(ns.args) != 2:
        print(f"Usage: python {sys.argv[0]} [-i FMT] [-o FMT] <bits> <bits>")
        print(f"   or: python {sys.argv[0]} [-i FMT] [-o FMT] <n>   (run n random test cases)")
        sys.exit(1)

    try:
        a_bits = parse_bits(ns.args[0], width)
        b_bits = parse_bits(ns.args[1], width)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    run_case(a_bits, b_bits, ns.in_fmt, ns.out_fmt)


if __name__ == "__main__":
    main()
