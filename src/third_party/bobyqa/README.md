# BOBYQA (third-party code)

Source: https://github.com/emmt/Algorithms (directory `bobyqa/`, commit
50ccbb3b09be798ee22a31bdcb2a81dbef8a6470, 2022-03-15).

C translation by Éric Thiébaut (2015) of Mike J. D. Powell's FORTRAN BOBYQA:

> M.J.D. Powell, "The BOBYQA algorithm for bound constrained optimization
> without derivatives", Technical Report DAMTP 2009/NA06, University of
> Cambridge (2009).

Licences: see `LICENSE.md` (copied unchanged from the source repository):
the C code is MIT ("Expat"); the original FORTRAN algorithm by Powell is listed
there under the GNU LGPL. Keep these files and this notice together if the code
is redistributed.

Only change made for optimsolution: fallback definitions of `M_PI` and
`M_SQRT2` in `bobyqa.c` (same values as POSIX `<math.h>`; `M_SQRT2` is used by
the algorithm, `M_PI` only by the test driver `bobyqa_test()`), so that the
file compiles with strict C99 and with MSVC. The algorithm itself is unchanged.

Reference check (2026-12-18): compiled with `gcc -std=c99 -DTESTING`, the test
driver runs Powell's own test (points on a circle, bounds [-1,1]); for
NPT = 2n+1 the result agrees with NLopt 2.11's BOBYQA (LN_BOBYQA, a separate C translation of
Powell's code made by S. G. Johnson,
which always uses NPT = 2n+1) to all printed digits, with the same number of
evaluations:

| n  | NPT | F (this code)        | F (NLopt)       | evaluations |
|----|-----|----------------------|-----------------|-------------|
| 10 | 21  | 5.601533972186465    | 5.601533972186  | 106 / 106   |
| 20 | 41  | 32.20305336883060    | 32.203053368831 | 182 / 182   |

The NPT = n+6 cases (n = 10: F = 5.680353888084283, a different local
minimum, as Powell notes for n = 10; n = 20: F = 32.20305336883057) cannot be
compared with NLopt, which ignores NPT.

The framework calls it through `localBOBYQA()` in `src/localsearch.cpp`
(local method name `bobyqa`, settings section `[bobyqa]`).
