# TRIM Python Utilities

Python tools for running **SRIM/TRIM** in batch mode and converting `COLLISON.txt` output into structured `.h5` or `.root` recoil track libraries.

Designed to efficiently generate reusable recoil-track libraries for downstream analysis.

---

# Repository Structure

```
trimRunner/
  trimRunner.py
  trimUtils.py
  callTrimRunner.sh
  mass_1.mas20.txt
  config/
    default.jsonc

collisionParser/
  collisionParser.py
  parserUtils.py
  callCollisionParser.sh
```

- `trimRunner` — Generates TRIM simulations
- `collisionParser` — Parses TRIM output into track libraries

---

# Part I — Running TRIM

## trimRunner.py

Runs SRIM/TRIM in batch mode using a JSON config file plus command line arguments.

Each run:

- Prints its run settings
- Creates a temporary SRIM working directory
- Writes `TRIM.in`
- Executes `TRIM.exe`
- Prints the run time and rate (nps/sec)
- Compresses `COLLISON.txt`
- Cleans up temporary files automatically

---

## Usage

From inside `trimRunner/`:

```bash
python trimRunner.py --config config/default.jsonc --runMode damage --ionSymbol 7Li --energy_keV 7000 --nps 1000
```

All arguments have defaults and can be omitted:

| Argument | Default | Description |
|------|------|------------|
| `--config` | `config/default.jsonc` | Config file |
| `--runMode` | `damage` | `"damage"` for tracks or `"efficiency"` for vacancy-production efficiency |
| `--ionSymbol` | `7Li` | e.g. 208Pb, 16O, etc. |
| `--energy_keV` | `1000` | Ion energy (integer keV) |
| `--nps` | `1000` | Number of primary ions |

To run several ions in parallel, list one `trimRunner.py` call per line in `callTrimRunner.sh` and run:

```bash
sh callTrimRunner.sh
```

Each run's printouts are prefixed with its ion, e.g. `[7Li]`. To estimate run time, do a short run first (e.g. `--nps 100`) and scale by the printed rate.

## Required SRIM Setup

Before running:

1. Open `TRIMAUTO` inside your SRIM installation.
2. Change the first line from:

```
0
```

to:

```
1
```

This enables batch execution. Note that launching TRIM via the SRIM interface resets this to 0, so you will need to set it back to 1 before running this script if you have used the SRIM GUI.

---

## Materials

Materials are defined in:

```
trimRunner/trimUtils.py
```

Currently implemented:

- `LiF`
- `Olivine`
- `Diamond`

To add a new material, modify `createMaterialsDict()` in `trimUtils.py`.

---

## Config files

An example configuration file, with comments, is provided:

```
trimRunner/config/default.jsonc
```

Comments use `//`.

---

### Required Config Fields

Your config must include:

| Key | Description |
|------|------------|
| `material` | Must exist in materials dictionary |
| `calcMode` | `"quick"` or `"full"` (`"fast"` is accepted as `"quick"`) |
| `outputPath` | Directory to store output files|
| `SRIM_TEMP_FOLDER` | Temporary working directory |
| `SRIM_FOLDER` | Path to SRIM installation |
| `massFile` | AME2020 mass table (`mass_1.mas20.txt`), path relative to where `trimRunner.py` is run |

---

### Notes
* In `damage` mode, output format is <material>_<ion>_<energy>keV.tar.gz. This is just a zipped ASCII file of the standard TRIM output
* In `efficiency` mode, output format is <material>_<ion>_efficiency.csv.
* In `efficiency` mode, energy_keV should be an energy where efficiency==1, typically a few keV is sufficient.
* In `damage` mode, energy_keV should be several hundred keV greater than the largest recoil you care about, allowing for "burn in"
  
---

# Part II — Parsing TRIM Output

## collisionParser.py

Converts `COLLISON.txt` (or `.gz`) into:

- `.h5`
- `.root`

---

## Usage

From inside `collisionParser/`:

```bash
python collisionParser.py <input.txt|.gz> <output.h5|.root>
```

Example:

```bash
python collisionParser.py LiF_7Li_7000keV.tar.gz tracks.h5
```

---

## Fast vs Full Modes

Parser now autodetects TRIM full damage cascades mode vs. fast mode.

---

## Artificial Energy Binning

TRIM output is not energy-binned. The parser imposes artificial binning (restricting number of written events in specific energy regions) to limit file size, and prevent low energy recoils from dominating the output.

Key parameters (inside `collisionParser.py`):

| Parameter | Current value | Description |
|------------|--------------|-------------|
| `energyRange_eV` | `[25, 6e6]` | Energy window (in eV) of recoils to retain |
| `spacing` | `"log"` | Energy bin spacing (`"linear"` or `"log"`) |
| `nBins` | `620` | Number of artificial energy bins |
| `maxEntriesPerBin` | `100` | Maximum number of entries written per bin |
| `nCores` | `8` | Number of cores to use for processing tracks |
| `maxCascadesToHold` | `1e6` | only relevant in 'full' mode. 1e6 cascades ~5GB peak RAM usage |
| `monoMode` | `False` | For not doing the downstream ion track generation, i.e. pure mono output|

---

## Output Structure

Each stored event contains:

- `ionEnergy_eV` - float, energy of the PKA at the start of the entry
- `xs_nm` - vector of floats, vacancy positions
- `ys_nm` - vector of floats
- `zs_nm` - vector of floats
- `nVacs` - vector of floats
- `displacedAtoms_Z` - vector of ints
- `recoilEnergies_eV` - vector of floats
- `recoilNums` - vector of ints, for each vacancy the index of the PKA step whose cascade produced it
- `pka_energies_eV` - vector of floats, PKA energy just prior to each collision
- `pka_xs_nm` - vector of floats, PKA collision positions
- `pka_ys_nm` - vector of floats
- `pka_zs_nm` - vector of floats

Row k of the `pka_*` vectors is the collision that started the cascade with `recoilNums == k`. To cut a track at a PKA energy E, find the first k with `pka_energies_eV[k] < E` and keep vacancies with `recoilNums < k`. The last row of `pka_*_nm` is the PKA endpoint.

Coordinates are offset and rotated so that each entry's PKA starts at the origin heading along +X.

---

# Dependencies

- Python 3
- SRIM/TRIM (installed separately)
- numpy
- pandas
- h5py (for `.h5` output)
- ROOT (for `.root` output)
- numba
- tqdm

---

# Design Philosophy

Instead of running thousands of mono-energetic TRIM simulations:

1. Simulate primaries slightly above your maximum energy of interest.
2. Extract lower-energy recoils from secondary cascades.
3. Build a reusable recoil-track library.
4. Apply detector efficiency separately in downstream analysis.

This dramatically reduces required TRIM runtime.

---

# Notes

- Efficiency curves are not embedded in the track library.
