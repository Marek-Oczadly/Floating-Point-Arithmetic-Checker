#!/usr/bin/env python3
"""
check_mult.py - multiply two FP8 E4M3 (E4M3FN, OCP spec) numbers.

Usage:
    python check_mult.py <8-bit binary> <8-bit binary>

Each argument is an 8-bit binary string (e.g. 01000000) interpreted as an
FP8 E4M3 value: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits.
The two values are multiplied exactly and the exact product is then
rounded to the nearest representable FP8 E4M3 value (ties to even),
saturating to the max finite value (448) or to NaN on overflow, matching
the E4M3FN behaviour used in ML hardware (no infinities, single NaN
encoding S.1111.111).
"""

import random
import sys
from fractions import Fraction

BIAS = 7
EXP_BITS = 4
MANT_BITS = 3


def parse_bits(arg):
    s = arg.strip()
    if len(s) != 8 or any(c not in "01" for c in s):
        raise ValueError(f"expected an 8-bit binary string (0/1 only), got {arg!r}")
    return s


def decode_e4m3(bits):
    """Return (Fraction value, is_nan). value is None if is_nan."""
    sign = bits[0]
    exp = int(bits[1:5], 2)
    mant = int(bits[5:8], 2)

    if exp == 0b1111 and mant == 0b111:
        return None, True  # NaN

    if exp == 0:
        # subnormal: value = mant/8 * 2^(1-bias)
        value = Fraction(mant, 8) * Fraction(1, 2 ** (BIAS - 1))
    else:
        # normal: value = (1 + mant/8) * 2^(exp-bias)
        value = (1 + Fraction(mant, 8)) * Fraction(2) ** (exp - BIAS)

    if sign == "1":
        value = -value

    return value, False


def _magnitude_table():
    """All representable non-negative magnitudes, as (Fraction, 7-bit code)."""
    table = []
    for exp in range(16):
        for mant in range(8):
            if exp == 0b1111 and mant == 0b111:
                continue  # reserved for NaN
            if exp == 0:
                val = Fraction(mant, 8) * Fraction(1, 2 ** (BIAS - 1))
            else:
                val = (1 + Fraction(mant, 8)) * Fraction(2) ** (exp - BIAS)
            code = format(exp, "04b") + format(mant, "03b")
            table.append((val, code))
    # virtual "next" value beyond the largest finite one; its bit pattern
    # is the reserved NaN code, so landing here (nearest or tie) means NaN.
    largest_val, _ = max(table, key=lambda t: t[0])
    step = largest_val - sorted(table, key=lambda t: t[0])[-2][0]
    table.append((largest_val + step, "NaN"))
    return table


_TABLE = _magnitude_table()


def encode_e4m3(value):
    """value: Fraction or None (NaN). Returns 8-char '0'/'1' string."""
    if value is None:
        return "0" + "1111111"

    sign = "1" if value < 0 else "0"
    v = abs(value)

    for val, code in _TABLE:
        if val == v:
            return sign + ("1111111" if code == "NaN" else code)

    lower = max((t for t in _TABLE if t[0] < v), key=lambda t: t[0], default=None)
    upper = min((t for t in _TABLE if t[0] > v), key=lambda t: t[0], default=None)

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
            # tie: round to even (LSB of the 7-bit exp+mant code == 0)
            lower_even = lower[1] != "NaN" and int(lower[1], 2) % 2 == 0
            chosen = lower if lower_even else upper

    code = chosen[1]
    return sign + ("1111111" if code == "NaN" else code)


def fmt_value(value):
    if value is None:
        return "NaN"
    return str(float(value))


def run_case(a_bits, b_bits, index=None):
    a_val, a_nan = decode_e4m3(a_bits)
    b_val, b_nan = decode_e4m3(b_bits)

    if a_nan or b_nan:
        product = None
    else:
        product = a_val * b_val

    result_bits = encode_e4m3(product)
    result_val, result_nan = decode_e4m3(result_bits)

    prefix = f"[{index}] " if index is not None else ""
    print(f"{prefix}Input A : {a_bits}  = {fmt_value(None if a_nan else a_val)}")
    print(f"{prefix}Input B : {b_bits}  = {fmt_value(None if b_nan else b_val)}")
    print(f"{prefix}Exact product: {fmt_value(product)}")
    print(f"{prefix}Result  : {result_bits}  = {fmt_value(None if result_nan else result_val)}")


def random_bits():
    return "".join(random.choice("01") for _ in range(8))


def main():
    if len(sys.argv) == 2:
        try:
            n = int(sys.argv[1])
            if n <= 0:
                raise ValueError
        except ValueError:
            print(f"Error: expected a positive integer number of random cases, got {sys.argv[1]!r}")
            sys.exit(1)

        for i in range(1, n + 1):
            a_bits = random_bits()
            b_bits = random_bits()
            run_case(a_bits, b_bits, index=i)
            if i != n:
                print("---")
        return

    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <8-bit binary> <8-bit binary>")
        print(f"   or: python {sys.argv[0]} <n>   (run n random test cases)")
        sys.exit(1)

    try:
        a_bits = parse_bits(sys.argv[1])
        b_bits = parse_bits(sys.argv[2])
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    run_case(a_bits, b_bits)


if __name__ == "__main__":
    main()
