# Floating-Point-Arithmetic-Checker

Python command line tools for checking low-precision floating point arithmetic
(FP8 E4M3, FP16, BF16) bit-by-bit, from the command line.

Three scripts are included:

| Script | Operation | Accumulation |
|---|---|---|
| [`check_mult.py`](#check_multpy) | multiply | none (exact product rounded straight to output) |
| [`check_mult_acc.py`](#check_mult_accpy--check_add_accpy) | multiply | FP16 |
| [`check_add_acc.py`](#check_mult_accpy--check_add_accpy) | add | FP16 |

All three take either two operands or a single count of random test cases, and
print each input's decoded decimal value alongside its bits.

## Requirements

Python 3.6+ (standard library only — no dependencies to install).

## `check_mult.py`

Multiplies two FP8 E4M3 (E4M3FN) numbers: the exact product is computed and
then rounded directly to the nearest representable FP8 E4M3 value
(round-to-nearest-even, saturating to NaN above 448 since E4M3FN has no
infinities).

```
python check_mult.py <8-bit binary> <8-bit binary>
python check_mult.py <n>              # run n random test cases
```

Examples:

```
> python check_mult.py 00111100 00111100
Input A : 00111100  = 1.5
Input B : 00111100  = 1.5
Exact product: 2.25
Result  : 01000001  = 2.25

> python check_mult.py 3
[1] Input A : 01101100  = 96.0
...
```

## `check_mult_acc.py` / `check_add_acc.py`

Same idea, but with a configurable input/output format and an explicit FP16
accumulation step, matching how low-precision hardware (e.g. FP8 GEMM units)
actually rounds: multiply/add the exact inputs, round that result into an
FP16 accumulator, then cast the accumulator down to the requested output
format.

```
python check_mult_acc.py [-i {fp8,fp16,bf16}] [-o {fp8,fp16,bf16}] <bits> <bits>
python check_mult_acc.py [-i {fp8,fp16,bf16}] [-o {fp8,fp16,bf16}] <n>

python check_add_acc.py  [-i {fp8,fp16,bf16}] [-o {fp8,fp16,bf16}] <bits> <bits>
python check_add_acc.py  [-i {fp8,fp16,bf16}] [-o {fp8,fp16,bf16}] <n>
```

- `-i` — format of both input operands (default `fp8`). Bit-string length must
  match the format (8 bits for `fp8`, 16 bits for `fp16`/`bf16`).
- `-o` — format of the final result (default `fp8`).

**Currently implemented:** `-i fp8` with `-o fp8` or `-o fp16`. Any other
combination (`fp16`/`bf16` inputs, or `bf16` output) prints a
`Not implemented: -i X -o Y is not supported yet.` placeholder and exits
with a non-zero status.

Examples:

```
> python check_mult_acc.py 01111110 01111110
Input A (fp8) : 01111110  = 448.0
Input B (fp8) : 01111110  = 448.0
Exact product      : 200704.0
FP16 accumulator   : 0111110000000000  = inf
Result (fp8) : 01111111  = nan

> python check_add_acc.py -o fp16 00111100 00111100
Input A (fp8) : 00111100  = 1.5
Input B (fp8) : 00111100  = 1.5
Exact sum          : 3.0
FP16 accumulator   : 0100001000000000  = 3.0
Result (fp16): 0100001000000000  = 3.0

> python check_add_acc.py -i fp16 -o fp8 0000000000000000 0000000000000000
Not implemented: -i fp16 -o fp8 is not supported yet.
```

## Number formats

- **FP8 E4M3 (E4M3FN)** — 1 sign bit, 4 exponent bits (bias 7), 3 mantissa
  bits. Supports subnormals. No infinities: values that would overflow
  (magnitude ≥ 464, or any operation on the reserved NaN pattern) saturate to
  the single NaN encoding `S.1111.111`. Max finite magnitude is 448.
- **FP16 (IEEE 754 binary16)** — 1 sign bit, 5 exponent bits (bias 15), 10
  mantissa bits. Standard IEEE infinities and NaN.
- **BF16** — 1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits. Not yet
  implemented by these scripts (any command using it prints the "not
  implemented" placeholder above).

Rounding is round-to-nearest, ties-to-even throughout, computed with exact
rational arithmetic (Python's `fractions.Fraction`) so results are correct
down to the last bit rather than subject to intermediate floating-point
error.
