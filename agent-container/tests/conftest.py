"""Make the ``gp_agent`` package importable from the tests directory."""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The shared sensitive-data package (copied into the images at build time).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "privacy"))

# The container's clock is UTC; a laptop's would hide timezone mistakes.
os.environ["TZ"] = "UTC"
time.tzset()
