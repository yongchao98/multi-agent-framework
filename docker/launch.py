"""Run an upstream script with a fixed random seed and without the 60 s wait after a refused request.

  python docker/launch.py SEED script.py
"""
import random
import runpy
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    random.seed(int(sys.argv[1]))
    time.sleep = lambda seconds: None
    sys.path.insert(0, str(Path(sys.argv[2]).resolve().parent))
    runpy.run_path(sys.argv[2], run_name="__main__")
