#!/bin/bash
# Wait for Step 4 (PID 29545) to complete, then run Steps 5-10
PID=29545
echo "$(date): Waiting for Step 4 (create_waveguide.py, PID $PID) to finish..."

while kill -0 $PID 2>/dev/null; do
    sleep 60
done

echo "$(date): Step 4 finished. Starting Steps 5-10..."
/Users/steven/Documents/GitHub/neuromorphic_optofluidic/run_remaining.sh 2>&1
echo "$(date): All Steps 5-10 complete."
