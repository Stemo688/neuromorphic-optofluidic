#!/bin/bash
# Run remaining simulations (Steps 5-10) sequentially.
# Step 4 (create_waveguide.py) should be complete before running this.
# Step 11 (3D validation) is separate — run overnight.

set -e
cd /Users/steven/Documents/GitHub/neuromorphic_optofluidic
PYTHON=/Users/steven/miniconda3/envs/meep-photonic/bin/python

echo "=========================================="
echo "Step 5: Mode Profiles"
echo "=========================================="
cd simulations/09_mode_profiles
$PYTHON mode_profiles.py
echo "CHECK: Infiltrated waveguide mode should be spatially confined"
echo ""

echo "=========================================="
echo "Step 6: Propagation Loss"
echo "=========================================="
cd ../10_propagation_loss
$PYTHON prop_loss.py
echo "CHECK: W1 should show low loss (~0.1-1 dB/a)"
echo ""

echo "=========================================="
echo "Step 7: Dynamic Rerouting"
echo "=========================================="
cd ../06_dynamic_rerouting
$PYTHON reroute.py
echo "CHECK: Different infiltration patterns direct power to different ports"
echo ""

echo "=========================================="
echo "Step 8: Convergence Study"
echo "=========================================="
cd ../07_convergence
$PYTHON convergence.py
echo "CHECK: Results should stabilize by resolution ~32-40 pixels/a"
echo ""

echo "=========================================="
echo "Step 9: Disorder Robustness"
echo "=========================================="
cd ../12_disorder
$PYTHON disorder.py
echo "CHECK: Coefficient of variation should be <15% for ±10% perturbation"
echo ""

echo "=========================================="
echo "Step 10: Partial Infiltration"
echo "=========================================="
cd ../13_partial_infiltration
$PYTHON partial.py
echo "CHECK: Transmission should increase monotonically with fill fraction"
echo ""

echo "=========================================="
echo "ALL STEPS 5-10 COMPLETE"
echo "=========================================="
echo "Next: Run Step 11 (3D validation) overnight:"
echo "  cd simulations/08_3d_validation && $PYTHON validate_3d.py"
