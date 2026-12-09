# cran-comments

## This submission

A patch release, 32 days after 0.6.1 (2026-11-07). It adds axis titles and labels to the
`plot()` methods of a grain ladder and a run (setting `xlab` or `ylab` stopped with "formal
argument matched by multiple actual arguments"), a `c()` method that binds built representations
into a set, a shorter `print()` of a ladder, and wrapping of long printed lines at the console
width. The C++ sources, `inst/` and DESCRIPTION apart from the version are unchanged from 0.6.1.

## R CMD check results

0 errors | 0 warnings | 0 notes on win-builder (R-devel and R-release)

## Test environments

* win-builder: R-devel (2026-11-17 r90926), `Status: OK`, check time 252 s
* win-builder: R-release (4.6.2), `Status: OK`, check time 215 s
* local Windows 11, R 4.6.1, `--as-cran`: 1 NOTE, the `grain_contrasts` example at 5.4 s elapsed on a
  loaded machine; the example is unchanged from 0.6.1, which CRAN checks without a note on every
  flavour

## Notes on things a search of the sources will find

**`globalenv()` in `R/folds.R`.** `.seed_state()` and `.restore_seed()` read and write
`.Random.seed` in the global environment, and they do so to leave the session as they found it:
every entry point that seeds a fold draw saves the stream first and restores it through
`on.exit()`, so a call to the package does not move the user's random state. No other object is
assigned there, and nothing else in the package writes to the global environment.

**`write.csv()` in `inst/reproduce/` and `inst/benchmark/`.** Those are command-line drivers, run
by the user with `Rscript` and not reachable from the package, from a test or from a vignette.
Neither carries a default output path: the reproduction driver takes its output directory as its
second argument, and the benchmark summariser writes a file only when `--csv=` names one. Nothing
in `R/` writes to disk except the exported `write_*()` functions, whose `file` argument is
required and whose examples write to `tempfile()` and `unlink()` it.

**`install.packages()` in error messages.** Several files name the command in the text of a
`stop()` when an optional package from `Suggests` is missing. Nothing is installed by the package.

## The torch learners

`torch` is in `Suggests`. Its runtime library is a separate download rather than part of the CRAN
installation, so the tests that fit a neural learner call
`skip_if_not(torch::torch_is_installed())` and skip themselves where it is absent. The examples on
those learners construct a specification and do not fit, so they run anywhere. No vignette uses
them.

## Downstream dependencies

None.
