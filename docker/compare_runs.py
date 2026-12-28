"""Check that two episode files hold the same paths, free-cell counts and beliefs."""
import sys

import numpy as np

with np.load(sys.argv[1]) as first, np.load(sys.argv[2]) as second:
    same = all(np.array_equal(first[key], second[key]) for key in ("positions", "free_cells", "beliefs"))
    print(f"{first['positions'].shape[0] - 1} steps, {'IDENTICAL' if same else 'DIFFERENT'}")
sys.exit(0 if same else 1)
