"""Test package.

The project root is put on sys.path here so `python3 -m unittest discover -s
tests` works from the project directory with no installation step.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
