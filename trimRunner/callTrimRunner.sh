#!/bin/bash
# Run them all in parallel
python3 trimRunner.py --config config/LiF_full.jsonc --runMode damage --ionSymbol 6Li --energy_keV 7000 --nps 10000 &
python3 trimRunner.py --config config/LiF_full.jsonc --runMode damage --ionSymbol 7Li --energy_keV 7000 --nps 10000 &
python3 trimRunner.py --config config/LiF_full.jsonc --runMode damage --ionSymbol 19F --energy_keV 7000 --nps 5000 &

# Wait for all background jobs to finish
wait
echo "All done."