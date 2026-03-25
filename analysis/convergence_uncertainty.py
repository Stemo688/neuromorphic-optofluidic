import numpy as np
data = np.load("/Users/steven/Documents/GitHub/neuromorphic_optofluidic/results/data/convergence.npz")
print("Keys:", sorted(data.keys()))
for key in sorted(data.keys()):
    print(f"  {key}: {data[key]}")

resolutions = data["resolutions"]
integrated = data["integrated_flux"]

# Estimate uncertainty as variation between res=32, 40, 48
high_res_mask = resolutions >= 32
high_res_vals = integrated[high_res_mask]
print(f"\nHigh-res values (>=32): {high_res_vals}")
print(f"Mean: {np.mean(high_res_vals):.6f}")
print(f"Std: {np.std(high_res_vals):.6f}")
print(f"Relative uncertainty: {np.std(high_res_vals)/np.mean(high_res_vals)*100:.1f}%")

# Use res=40 value and spread between 32-48 as error bar
val_32 = integrated[resolutions == 32][0] if 32 in resolutions else None
val_40 = integrated[resolutions == 40][0] if 40 in resolutions else None
val_48 = integrated[resolutions == 48][0] if 48 in resolutions else None
print(f"\nRes 32: {val_32}")
print(f"Res 40: {val_40}")
print(f"Res 48: {val_48}")
if val_32 and val_48:
    spread = abs(val_48 - val_32) / 2
    print(f"Half-spread (error bar estimate): {spread:.6f}")
    if val_40:
        print(f"Relative to res=40 value: {spread/val_40*100:.1f}%")
