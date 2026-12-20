#!/usr/bin/env python3
"""Entry point for read-only real/sim laboratory qualification acquisition."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from openreal2sim.learning.so101.lab_toolkit.qualification_capture import main
if __name__=='__main__':raise SystemExit(main())
