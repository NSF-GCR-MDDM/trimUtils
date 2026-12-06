import sys
import gzip
import numpy as np
import parserUtils

#Usage: python extractEfficiency.py <input .gz or .txt> <output .csv>
#Builds a vacancy-production efficiency curve (probability a recoil of energy E makes at least one vacancy) from a damage-mode
#TRIM run, instead of separate efficiency-mode runs. Every time the PKA leaves a collision with energy E, that is a recoil
#of energy E inside the bulk. It counts as producing damage if any vacancy comes after it in the same throw.
#Output is the same format as trimRunner's efficiency mode, so loadEfficiencyCurve in mesoSPIM_sim reads it unchanged.

################
##RUN SETTINGS##
################
binWidth_eV = 1. #Same 1 eV (0.001 keV) step as trimRunner efficiency mode
maxEnergy_eV = 5e5 #States above this are ignored. The curve should reach 1 well below this

#################
##INPUT PARSING##
#################
if len(sys.argv)<3:
  print("Error! Usage is:\n\n\tpython extractEfficiency.py <input file .gz or .txt> <output file name .csv>\n\nExiting!")
  sys.exit()

inpFileName = sys.argv[1]
if inpFileName.endswith(".gz"):
  inpFile = gzip.open(inpFileName, "rt", encoding="utf-8", errors="replace")
elif inpFileName.endswith(".txt"):
  inpFile = open(inpFileName, "rt", encoding="utf-8", errors="replace")
else:
  print(f"Error! Acceptable input file types are .gz or .txt.\nYou passed in {inpFileName}!\n")
  sys.exit()

outputFileName = sys.argv[2]
if not outputFileName.endswith(".csv"):
  print(f"Error! Output file must be .csv.\nYou passed in {outputFileName}!\n")
  sys.exit()

initialEnergy_eV = parserUtils.getInitialEnergy(inpFile)
mode = parserUtils.getMode(inpFile)

#####################################
##COUNT STATES, AND THOSE WITH DAMAGE##
#####################################
nBins = int(maxEnergy_eV/binWidth_eV)
nStates = np.zeros(nBins, dtype=np.int64) #All states in each energy bin
nDamaging = np.zeros(nBins, dtype=np.int64) #States in each energy bin with at least one vacancy after them

nThrows = 0
EOF = False
while not EOF:
  if mode=="full":
    primary_steps_arr,cascades_arr,EOF = parserUtils.read_throw_from_csv(inpFile)
  else:
    primary_steps_arr,cascades_arr,EOF = parserUtils.read_throw_from_csv_fast(inpFile)
  if primary_steps_arr.shape[0]==0:
    continue
  nThrows+=1
  if nThrows%500==0:
    print(f"Processed {nThrows} throws")

  #Last step whose cascade left a vacancy, -1 if none. In full mode cascades_arr only holds vacancies, in fast mode
  #every collision is listed with its vacancy count
  if cascades_arr.shape[0]==0 or not np.any(cascades_arr["nVacs"] > 0):
    lastStep = -1
  else:
    lastStep = cascades_arr["cascadeNum"][cascades_arr["nVacs"] > 0].max() - 1

  #States: the ion at its initial energy, and the PKA just after each listed collision. Including the state after the
  #last collision matters: it never makes another vacancy, and leaving it out would bias the efficiency high
  nSteps = primary_steps_arr.shape[0]
  stateEnergies_eV = np.empty(nSteps+1)
  stateEnergies_eV[0] = initialEnergy_eV
  stateEnergies_eV[1:] = primary_steps_arr["energy_eV"] - primary_steps_arr["recoilEnergy_eV"]
  #State 0 is followed by step 0 onward, state k+1 (after collision k) by step k+1 onward
  firstStepAfter = np.arange(nSteps+1)
  damaging = firstStepAfter <= lastStep

  #Histogram, ignoring states above maxEnergy_eV (and any negative energies)
  inRange = (stateEnergies_eV >= 0) & (stateEnergies_eV < maxEnergy_eV)
  bins = (stateEnergies_eV[inRange]/binWidth_eV).astype(np.int64)
  nStates += np.bincount(bins, minlength=nBins)
  nDamaging += np.bincount(bins[damaging[inRange]], minlength=nBins)

inpFile.close()

###############
##WRITE CURVE##
###############
#Write every non-empty bin up to maxEnergy_eV. Empty bins are skipped, loadEfficiencyCurve interpolates across them
binCenters_keV = (np.arange(nBins) + 0.5)*binWidth_eV/1e3
nWritten = 0
minStates = None
with open(outputFileName,"w") as outFile:
  outFile.write("Ion energy (keV),efficiency\n")
  for i in range(nBins):
    if nStates[i]==0:
      continue
    eff = nDamaging[i]/nStates[i]
    outFile.write(f"{binCenters_keV[i]:.4f},{eff:.5f}\n")
    nWritten += 1
    minStates = nStates[i] if minStates is None else min(minStates, nStates[i])

print(f"Used {nThrows} throws. Wrote {nWritten} bins to {outputFileName}, fewest states in a written bin = {minStates}")