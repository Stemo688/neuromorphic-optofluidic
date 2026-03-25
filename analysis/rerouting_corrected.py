import numpy as np
data = np.load("/Users/steven/Documents/GitHub/neuromorphic_optofluidic/results/data/rerouting.npz")
freqs = data["freqs"]
mask = (freqs > 0.22) & (freqs < 0.28)

# Blocked baseline
baseline_a = np.sum(data["blocked_a"][mask])
baseline_b = np.sum(data["blocked_b"][mask])

print("=== RAW REROUTING RESULTS ===")
print(f"{'Config':<15} {'Port A':>10} {'Port B':>10} {'A/(A+B)':>10}")
for config in ["route_A", "route_B", "split_AB", "blocked"]:
    pa = np.sum(data[f"{config}_a"][mask])
    pb = np.sum(data[f"{config}_b"][mask])
    total = pa + pb
    ratio = pa/total if total > 0 else 0
    print(f"{config:<15} {pa:10.6f} {pb:10.6f} {ratio:10.3f}")

print("\n=== BASELINE-SUBTRACTED (blocked subtracted) ===")
print(f"Baseline: Port A = {baseline_a:.6f}, Port B = {baseline_b:.6f}")
print(f"{'Config':<15} {'Port A':>10} {'Port B':>10} {'A/(A+B)':>10}")
for config in ["route_A", "route_B", "split_AB"]:
    pa = np.sum(data[f"{config}_a"][mask]) - baseline_a
    pb = np.sum(data[f"{config}_b"][mask]) - baseline_b
    total = pa + pb
    ratio = pa/total if total > 0 else 0
    print(f"{config:<15} {pa:10.6f} {pb:10.6f} {ratio:10.3f}")
