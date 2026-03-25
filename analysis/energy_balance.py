"""Verify R + T + Loss = 1 from saved data."""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


def verify_energy_balance():
    print("Energy balance verification requires running simulations first.")
    print("Use simulations/11_reflection/energy_balance.py to generate data.")


if __name__ == "__main__":
    verify_energy_balance()
