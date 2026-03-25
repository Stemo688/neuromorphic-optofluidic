# Check what propagation loss data exists
import os
data_dir = "/Users/steven/Documents/GitHub/neuromorphic_optofluidic/results/data/"
for f in sorted(os.listdir(data_dir)):
    print(f)

# Check the prop_loss script to see if it saved data
prop_script = "/Users/steven/Documents/GitHub/neuromorphic_optofluidic/simulations/10_propagation_loss/prop_loss.py"
with open(prop_script) as f:
    content = f.read()
# Check if data was saved to npz
if "savez" in content:
    print("\nProp loss saves data")
    # find the savez line
    for line in content.split('\n'):
        if 'savez' in line:
            print(f"  {line.strip()}")
else:
    print("\nProp loss does NOT save data to npz — only makes figures")
