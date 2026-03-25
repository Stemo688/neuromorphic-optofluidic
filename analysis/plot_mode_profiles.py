"""Plot mode profiles from saved data."""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


def plot_mode_profiles():
    print("Mode profile plotting requires running simulations first.")
    print("Use simulations/09_mode_profiles/mode_profiles.py to generate mode profiles.")


if __name__ == "__main__":
    plot_mode_profiles()
