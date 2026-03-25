"""Plot transmission spectra from saved data."""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


def plot_transmission():
    data = np.load("../results/data/infiltration_sweep.npz")
    freqs = data["freqs"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for key in sorted(data.files):
        if key != "freqs":
            ax.plot(freqs, data[key], label=key, linewidth=1.0, alpha=0.8)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("Infiltration Sweep — All Configurations")
    ax.set_xlim(FMIN, FMAX)
    ax.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig("../results/figures/all_transmission.png", dpi=300)
    plt.savefig("../results/figures/all_transmission.pdf")
    print("Transmission plot saved.")


if __name__ == "__main__":
    plot_transmission()
