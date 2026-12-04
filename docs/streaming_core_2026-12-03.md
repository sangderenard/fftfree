# The streaming core (2026-12-03)

This work was done in the copy of fftfree vendored into spectral-analyzer
(`third_party/fftfree`, imported from `642dcf4`), where it serves the T4 wave
solver. It was measured there with `bench/` against pocketfft C++, MKL (torch
CPU) and cuFFT. The method, the data and where fftfree stands are in
`bench/README.md`. Only `eigen_fft.hpp` and `butterfly_kernel.hpp` changed. The
CFFI, CMake and STFT commits made here since `642dcf4` do not touch either
file.

**WorkerPool fix.**
`WorkerPool::worker_loop` in `eigen_fft.hpp` joins each job once, by job
generation. Before the fix, a worker that had drained a job and decremented
`pending` saw `active` still set, re-entered the job and decremented again.
The caller then returned while another worker was still inside a chunk: one
chunk of a batched transform intermittently wrong, for every kernel.

**Changes.**

- **Stockham radix:** radix 4 is the default (`ButterflyScatterRadix4`). Radix 8
  (`ButterflyScatterRadix8`) is exact but no faster under MSVC. Either is
  selected by `ButterflyConfig::radix` / `PlanRuntimeConfig::radix`.
- **Transpose-free 2D:** `fft_inplace_2d_planes` takes several planes in one
  call. With the Stockham kernel the axis-1 pass reads 8 consecutive rows as
  its lanes, with no transpose and no scratch plane. Other kernels keep the
  transposes, now threaded on the plan's dispatcher. `fft_inplace_2d` calls it
  with one plane.
- **Twiddles** are computed in double, then rounded. Forward error went from
  6e-7 to 2e-7.
- **Bounds checks:** one per lane and axis, not one per element.
- **Strided-gather prefetch:** when an axis stride crosses a page, the load
  loop prefetches `EIGFFT_GATHER_AHEAD` (16) elements ahead. The axis-1 load at
  4096^2 went from 40 to 19 ms.
- **Fused copies:** when a worker's lanes are contiguous, the forward
  transform's last radix-4 pass writes the layout directly. The first pass
  reads it directly while the pass spans at most half the OS-reported
  last-level cache (`detail::fuse_load_max_bytes`).
- **Result, one thread, round trip (Ryzen 9 7900X):** fftfree takes 0.63-0.93x
  pocketfft's time in every cell but one (a single 256^2 band, 1.10x), and
  0.97x MKL's at 4096^2. fftfree's own tests, `restore_test` and
  `threads_trace_test` pass.
- **Small-plane threading:**
  - `AxisLayout` has an optional block level (`batch_block`, `block_stride`),
    so the axis-1 pass over every plane is one layout and one dispatch.
    Blocked layouts are for the Stockham kernel only.
  - A worker claims up to `EIGFFT_STOCKHAM_GROUPS_PER_CLAIM` (8) adjacent lane
    groups at a time, so adjacent rows stay on one core.
  - The pool builds each job's callable, dropout wrapper and SEH context once
    per worker, not once per chunk.
  - Threaded result: 0.40-0.84x pocketfft's time in every cell, and 0.67-0.88x
    MKL's from 2048^2 with 1 band, from 1024^2 with 8 bands and from 512^2 with
    32 bands (`bench/results/fftfree_v4.jsonl`).
- **complex128 and the 1 GiB cells:** the bench runs either precision
  (`bench/results/fftfree_c128.jsonl`, `fftfree_c64_big.jsonl`). At its best thread
  count, c128 fftfree takes 0.18-0.82x pocketfft's time in every cell. It is faster
  than MKL from 2048^2 with 1 band and from 512^2 with 8 or 32 bands. With host copies
  counted it is faster than cuFFT in every cell. Its round-trip error is 5-8e-16. On
  one core it is behind: 1.07-2.04x pocketfft's time and 1.01-1.50x MKL's. c64 on one
  core is also behind at 8 x 4096^2 (1.22x pocketfft's time).
- **Split re/im endpoints (2026-12-03, late):** `AxisLayout` has optional
  `split_in_re/im` and `split_out_re/im` (Stockham, plain C2C only; `validate_fft_axis`
  refuses them otherwise). A load reads its elements from two real arrays instead of
  `base`; a store writes them to two real arrays. `fft_2d_planes_split` uses them on the
  first and last pass of a multi-plane 2D transform; `fft_inplace_2d_planes` is that call
  with no endpoints. Other kernels pack and unpack on the plan's dispatcher.
  - The normal path's round trip is unchanged: c64 and c128, 1 and 8 threads, 512^2 to
    2048^2, 1 and 8 bands, 0.94-1.03x the previous build's time (run-to-run noise).
    fftfree's tests, `restore_test` and `threads_trace_test` pass.
  - The split store writes two half-lines on two pages per element where the complex
    store writes one line. In Spectral's T4 (separate real and imaginary fields) it pays
    from 4 threads (10-17 % per step at 8 threads, 6-18 % more at 16) and loses on 1 and
    2 threads, where separate sweeps are faster. The result is the same to the bit.
