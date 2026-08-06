"""Zero-dependency BCa paired bootstrap + sign-flip permutation library.

Vendored from rezolved/rail-arf-serving
(tasks/t0009_extract_bootstrap_compare_library/code/bootstrap_compare).

Only the import paths have been changed to relative imports so the package
works in-tree under ``src/benchmark/bootstrap_compare``. The numerical
algorithms, constants (seed=12345, n_resamples=5000), and public API are
preserved verbatim for reproducibility.
"""

from .bca import (
    PairedDelta,
    bca_paired_bootstrap_delta,
)
from .constants import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    PERMUTATION_ITERATIONS,
    Statistic,
)
from .permutation import (
    SignFlipResult,
    sign_flip_permutation,
)

__all__ = [
    "BOOTSTRAP_ITERATIONS",
    "BOOTSTRAP_SEED",
    "CONFIDENCE_LEVEL",
    "PERMUTATION_ITERATIONS",
    "PairedDelta",
    "SignFlipResult",
    "Statistic",
    "bca_paired_bootstrap_delta",
    "sign_flip_permutation",
]
