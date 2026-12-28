# XENO exact numerics

**BF16 arithmetic that is exact, associative and verifiable.**

A BF16 value is `(-1)^S * (128 + M)/128 * 2^(E-127)`, so `(-1)^S * (128 + M)` is an
exact 9-bit integer. Group weights by exponent and a dot product becomes a sum of
exact `int64` bucket terms. That single identity gives you:

- **Associativity**: FP32 addition becomes order-independent, `1T == 8T`,
  `memcmp == 0`.
- **No catastrophic cancellation**: `+1e18, 3.141593, -1e18` sums to
  `3.141593`, where `f32` gives `-4.08e13` and `f64` gives `0.000`.
- **Dual-blind matmul**: a server can compute over weights and activations it
  cannot see, returning 49 `int64` values (392 B) with `|y - gt| = 0.00e+00`.
- **Verifiable inference**: a Freivalds proof in `GF(2^61-1)` catches a 1-bit
  server cheat with probability `1 - 2^-61`.

[![Code](https://img.shields.io/badge/source-this%20repository-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Why it matters

Floating point is not associative, so parallel reductions, GPU kernels and
distributed matmuls return different bits depending on the schedule. Bucket
accumulation makes the result a function of the inputs only. That is the
difference between "close enough" and "reproducible on any machine, in any
order". It also turns a matmul into integer work, which is exactly what
`vpmaddwd` wants.

## Measured

- `1T == 8T`, bit-identical across thread counts.
- Cancellation cases above reproduced exactly.
- AVX2 `vpmaddwd` BF16 GEMV with **zero float instructions**
  (`B_avx == B_sc`, `|y - gt| = 0.00e+00`).
- Exponent-space meta-learning: 7 gradients on a frozen tensor, MSE
  `1.81 -> 9.84e-30`.
- Freivalds check over `GF(2^61-1)`, failure probability `2^-61`.

## Honest limits

- The bucket representation costs memory and integer ALU work; on a
  bandwidth-bound CPU it is slower than plain BF16 unless you need exactness or
  verifiability.
- Exactness is over the BF16 inputs. It does not make an FP32 model exact, it
  makes the BF16 arithmetic exact.
- The prototypes are research code with self-checks, not a hardened library.

## Status

The sources are published here: `usecases/xeno_bucket/` (the int64 bucket
accumulator and its AVX2 GEMV) and `usecases/xeno_plusultra/` (the verifiable
inference and Freivalds prototypes). The monorepo remains the source of truth.

Verified from this tree with MinGW (i7-7660U, 2C/4T): all eight prototypes build
with `gcc -O2 -mavx2 -mfma -mbmi -mbmi2 -fopenmp ... -lm` (`-lbcrypt` for
`plus_ultra4`). They are research prototypes with self-checks, not a hardened
library.

Re-ran all eight here: each builds and runs, and **all exit RC=0**. One real
defect was found and fixed in the process: `bucket4.c` #19 reported
`max|dy|=7.63e-06 -> FAIL`, because the C reference `(c2*x + c1)*x + c0` was
contracted into FMA by GCC (`-mfma`), while the emitted JIT uses separate
`mulss`/`addss` with no FMA. The reference is now evaluated with the same
operation order (volatile intermediates), and the check reports
`max|dy|=0.00e+00 -> EXACT`. The JIT was always bit-exact; the comparison was
wrong.

Re-run here under **WSL/Linux** (gcc 13.3), where `plus_ultra4` uses the `memfd`
JIT path instead of `VirtualAlloc`: #19 first **hung**. The cause was a real bug:
in the Linux `stageB` machine code the `jb loop` displacement was copied from the
Windows variant (`0xED`, -19), but the Linux prologue is 2 bytes shorter, so it
jumped back to `xor ecx,ecx` (offset 0), resetting the counter every iteration.
The displacement is now `0xEF` (-17), targeting `mov al,[rdi+rcx]`. All five then
pass: #16 `SHA256=MATCH`, #17 `EXACT`, #18 `memcmp==0: EXACT`, #19 `EXACT`,
#20 `Proof=VERIFIED`, `BATCH D4 RC=0`.

### Uniform `F_p` Sampling Fix (`f66cd4e`) & Production Receipts

- **Fixed in `plus_ultra1.c` (`f66cd4e`):** replaced `rng & MERSENNE61` with `rng % MERSENNE61` for exact `Uniform(F_{2^61-1})` sampling (`BATCH D1 RC=0`; binary `{0,1}` challenges miss ~50% of single-entry forgeries).
- **Production CLI & PyTorch hook:** for OS CSPRNG (`getrandom` / `BCryptGenRandom`), post-commitment SHA-256 receipts, BF16 subnormal `2^134` embedding, and live PyTorch `bfloat16` hooks, see [`xeno-algebraic-jewels`](https://github.com/bahira/xeno-algebraic-jewels) (`apps/xeno_receipt_cli.c`, `python/xeno_receipt_torch.py`).

## License

MIT.
