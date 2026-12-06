import os
import numpy as np
import pickle
import uuid
import shutil
import gzip
import tarfile
import trimUtils
import sys
import argparse
import time

#runMode, ion, energy and nps come from the command line so one config covers every run
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config/default.jsonc", help="Config file")
parser.add_argument("--runMode", default="damage", help="'damage' for tracks, 'efficiency' for efficiency curves")
parser.add_argument("--ionSymbol", default="7Li", help="e.g. 7Li, 19F, 208Pb")
parser.add_argument("--energy_keV", type=int, default=1000, help="Starting ion energy (keV)")
parser.add_argument("--nps", type=int, default=1000, help="Number of ions to throw")
args = parser.parse_args()

inpFilename = args.config
input_data = trimUtils.parseConfig(inpFilename)
mass_dict = trimUtils.createMassDict(input_data["massFile"])
materials_dict = trimUtils.createMaterialsDict()
input_data["runMode"] = args.runMode
input_data["ionSymbol"] = args.ionSymbol
input_data["energy_keV"] = args.energy_keV
input_data["nps"] = args.nps

trimUtils.checkTrimArgs(input_data,mass_dict,materials_dict)

target_name = input_data["material"]
ion_name = input_data["ionSymbol"]
outputFolder = input_data["outputPath"]
runMode = input_data["runMode"]
energy = input_data["energy_keV"]
nps = input_data["nps"]
SRIM_EXE_PATH= input_data["SRIM_FOLDER"]
SRIM_TMP_PATH =input_data["SRIM_TEMP_FOLDER"]
SRIM_EXE_PATH= input_data["SRIM_FOLDER"]
SRIM_TMP_PATH =input_data["SRIM_TEMP_FOLDER"]

#Print run settings as one string so parallel runs' settings don't interleave in the terminal
print(f"[{ion_name}] Run settings:\n"
      f"[{ion_name}]   config     = {inpFilename}\n"
      f"[{ion_name}]   material   = {target_name}\n"
      f"[{ion_name}]   runMode    = {runMode}\n"
      f"[{ion_name}]   calcMode   = {input_data['calcMode']}\n"
      f"[{ion_name}]   energy_keV = {energy}\n"
      f"[{ion_name}]   nps        = {nps}\n"
      f"[{ion_name}]   outputPath = {outputFolder}", flush=True)

output_base_name = f"{target_name}_{ion_name}"

# Create new SRIM run folder, go there
runFolder = trimUtils.makeTempSRIMFolder(f"{target_name}_{ion_name}",SRIM_TMP_PATH,SRIM_EXE_PATH)
try:
  os.chdir(runFolder)

  if runMode=="damage":
    output_base_name += f"_{energy}keV"
    txt_path = os.path.join(outputFolder, f"{output_base_name}.txt")
    tar_path = os.path.join(outputFolder, f"{output_base_name}.tar.gz")
    if os.path.exists(txt_path):
      os.remove(txt_path)
    if os.path.exists(tar_path):
      os.remove(tar_path)

    # Run SRIM return location of collison.txt [sic] 
    startTime = time.time()
    collison_path = trimUtils.runSRIM(runFolder,input_data,mass_dict,materials_dict)
    runTime_sec = time.time() - startTime
    print(f"[{ion_name}] Run took {runTime_sec:.1f} seconds for {nps} nps, with a rate of {nps/runTime_sec:.3g} nps/sec")

    # Move and compress output
    os.replace(collison_path, txt_path)

    # Create .tar.gz
    with tarfile.open(tar_path, "w:gz") as tar:
      tar.add(txt_path, arcname=os.path.basename(txt_path))
    os.remove(txt_path)

  elif runMode=="efficiency":
    output_base_name += "_efficiency"
    csv_path = os.path.join(outputFolder, f"{output_base_name}.csv")
    energies = np.arange(0.001,energy,0.001) #keV
    output_efficiencies = []

    for energy in energies:
      input_data["energy_keV"] = energy
      # Run SRIM, return location of collison.txt [sic] 
      collison_path = trimUtils.runSRIM(runFolder,input_data,mass_dict,materials_dict)

      #Parse output, essentially just count # of "Summary of Above Cascade"
      nDamagelessPrimaries = 0
      with open(collison_path, "r") as f:
        for line in f:
          # Every completed cascade ends with "Summary of Above Cascade"
          if "Vacancies         = 000000.0" in line:
            nDamagelessPrimaries += 1

      #Calculate fraction of # damage producing recoils / nps
      eff = float(nps-nDamagelessPrimaries)/float(nps)

      #Append to CSV
      output_efficiencies.append(eff)
      os.remove(collison_path)
      print(f"TRIM run completed successfully for E={energy} keV, eff={eff}")
      if eff >= 1.:    
        print(f"Efficiency saturated (>0.999) at {energy:.3f} keV — stopping sweep.")
        break
    
    with open(csv_path,"w") as outFile:
      line="Ion energy (keV),efficiency\n"
      outFile.write(line)
      for i in range(0,len(output_efficiencies)):
        line=f"{energies[i]:.4f},{output_efficiencies[i]:.5f}\n"
        outFile.write(line)
finally:
  os.chdir(SRIM_TMP_PATH)
  shutil.rmtree(runFolder, ignore_errors=True)
