"""Homology of surfaces from copies of one small graph module.

The exact homology code, the surface generators and the first transformer live in ../before_morse and are
shared, not copied. Importing this package makes them importable, so import it before homology_model."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "before_morse"))
