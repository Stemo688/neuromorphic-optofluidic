import numpy as np
import glob
import os

# Read the disorder simulation output to extract per-realization data
# Check what data files exist from disorder runs
data_dir = "/Users/steven/Documents/GitHub/neuromorphic_optofluidic/results/data/"
for f in sorted(os.listdir(data_dir)):
    print(f"  {f}")

# The disorder script may not have saved per-realization data to npz
# Let's check the disorder script to understand what was saved
disorder_script = "/Users/steven/Documents/GitHub/neuromorphic_optofluidic/simulations/12_disorder/disorder.py"
with open(disorder_script) as f:
    content = f.read()
print("\n=== DISORDER SCRIPT (last 80 lines) ===")
print('\n'.join(content.split('\n')[-80:]))
