# Lets the tests in exp/tests import the exp scripts and find the repository root.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
