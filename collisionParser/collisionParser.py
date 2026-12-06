import sys
import gzip
import multiprocessing as mp
import tqdm
import numpy as np
import os
import array
import h5py
import parserUtils
import time

#Usage: python3 <input filename> <output filename> <mode='fast' or 'full'>

def main():
  ################
  ##RUN SETTINGS##
  ################
  #Only save recoils with energies in this range. In general you should start your TRIM run at least a few hundred keV
  #above the max range to allow for 'burn in'
  energyRange_eV = [25,6e6]

  #We impose artificial limits in the number of recoils we store within given energy ranges. This keeps us from
  #being overwhelmed by low-energy recoils
  spacing = "log"
  nBins = 620
  maxEntriesPerBin = 100

  #RAM/CPU settings
  nCores = 8
  maxCascadesToHold = 2e7 #, only relevant in 'full' mode. 1e6 cascades ~5GB peak RAM usage

  monoMode=False #For not doing the fancy downstream ion track generation, i.e. pure mono output

  #################
  ##INPUT PARSING##
  #################
  if len(sys.argv)<3:
    print("Error! Usage is:\n\n\tpython <input file .gz or .txt> <output file name .h5 or .root>\n\nExiting!")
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
  if outputFileName.endswith(".root"):
    outputFileType = "root"
  elif outputFileName.endswith(".h5"):
    outputFileType = "h5"
  else:
    print(f"Error! Acceptable output file types are .root or .h5.\nYou passed in {outputFileName}!\n")
    sys.exit()
    
  #Get base path of output name, make if doesn't exist
  outDir = os.path.dirname(os.path.abspath(outputFileName))
  if outDir and not os.path.isdir(outDir):
    os.makedirs(outDir, exist_ok=True)
  
  ######################
  ##GET INITIAL ENERGY##
  ######################
  initialEnergy_eV = parserUtils.getInitialEnergy(inpFile)

  ###############################
  ##DETERMINE FAST OR FULL MODE##
  ###############################
  mode = parserUtils.getMode(inpFile)

  ######################################################
  ##DETERMINE MAX ENTRIES TO BE WRITTEN TO OUTPUT FILE##
  ######################################################
  if spacing=="linear":
    bin_edges = np.linspace(energyRange_eV[0],energyRange_eV[1],nBins+1)
  else:
    bin_edges = np.logspace(np.log10(energyRange_eV[0]), np.log10(energyRange_eV[1]), nBins + 1)

  counts_per_bin = np.zeros(len(bin_edges) - 1)

  ##################
  ##PREPARE OUTPUT##
  ##################
  if outputFileType=="root":
    import ROOT
    outputFile = ROOT.TFile(outputFileName,"RECREATE")
    tree = ROOT.TTree("trimTree","")

    ionEnergy_eV = array.array("f",[0.])
    xs = ROOT.std.vector("float")()
    ys = ROOT.std.vector("float")()
    zs = ROOT.std.vector("float")()
    nVacs = ROOT.std.vector("float")()
    displacedZs = ROOT.std.vector("unsigned char")()
    recoilEnergies_eV = ROOT.std.vector("float")()
    recoilNums = ROOT.std.vector("short")()
    pkaEnergies_eV = ROOT.std.vector("float")()
    pka_xs = ROOT.std.vector("float")()
    pka_ys = ROOT.std.vector("float")()
    pka_zs = ROOT.std.vector("float")()

    tree.Branch("ionEnergy_eV", ionEnergy_eV, "ionEnergy_eV/F")
    tree.Branch("recoilNums", recoilNums)
    tree.Branch("xs_nm", xs)
    tree.Branch("ys_nm", ys)
    tree.Branch("zs_nm", zs)
    tree.Branch("nVacs", nVacs)
    tree.Branch("displacedAtoms_Z", displacedZs)
    tree.Branch("recoilEnergies_eV", recoilEnergies_eV)
    tree.Branch("pka_energies_eV", pkaEnergies_eV)
    tree.Branch("pka_xs_nm", pka_xs)
    tree.Branch("pka_ys_nm", pka_ys)
    tree.Branch("pka_zs_nm", pka_zs)

    branches = [ionEnergy_eV,xs,ys,zs,nVacs,displacedZs,recoilEnergies_eV,recoilNums,pkaEnergies_eV,pka_xs,pka_ys,pka_zs]
  else:
    maxEntries = nBins*maxEntriesPerBin
    outputFile = h5py.File(outputFileName, "w")

    dt_float = h5py.vlen_dtype(np.float32)
    dt_uint8 = h5py.vlen_dtype(np.uint8)
    dt_int16 = h5py.vlen_dtype(np.int16)

    d_ionE = outputFile.create_dataset("ionEnergy_eV", shape=(maxEntries,), maxshape=(maxEntries,), dtype=np.float32, chunks=True)

    d_xs = outputFile.create_dataset("xs_nm", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)
    d_ys = outputFile.create_dataset("ys_nm", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)
    d_zs = outputFile.create_dataset("zs_nm", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)

    d_nv = outputFile.create_dataset("nVacs", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)
    d_disZ = outputFile.create_dataset("displacedAtoms_Z", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_uint8, chunks=True)
    d_recoilE = outputFile.create_dataset("recoilEnergies_eV", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)
    d_recoilNums = outputFile.create_dataset("recoilNums", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_int16, chunks=True)

    d_pkaE = outputFile.create_dataset("pka_energies_eV", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)
    d_pka_xs = outputFile.create_dataset("pka_xs_nm", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)
    d_pka_ys = outputFile.create_dataset("pka_ys_nm", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)
    d_pka_zs = outputFile.create_dataset("pka_zs_nm", shape=(maxEntries,), maxshape=(maxEntries,), dtype=dt_float, chunks=True)

    branches = (d_ionE,d_xs, d_ys, d_zs, d_nv, d_disZ, d_recoilE, d_recoilNums, d_pkaE, d_pka_xs, d_pka_ys, d_pka_zs)

  #######################################
  ##PARSE, PROCESS, AND WRITE IN CHUNKS##
  #######################################
  startTime = time.time()

  #Pass 1: choose which entries to save, spread at random across all throws in the file
  if not monoMode:
    print("Selecting entries")
    selected = parserUtils.selectEntries(inpFile,mode,initialEnergy_eV,bin_edges,maxEntriesPerBin)

  nCascadesInBuffer = 0
  nThrowsProcessed = 0
  nEventsWritten = 0
  throwBuffer = []
  EOF = False
  while not EOF:
    #Read one throw
    if mode=="full":
      primary_steps_arr,cascades_arr,EOF = parserUtils.read_throw_from_csv(inpFile)
    else:
      primary_steps_arr,cascades_arr,EOF = parserUtils.read_throw_from_csv_fast(inpFile)
   
    nThrowsProcessed+=1
    if nThrowsProcessed%500==0:
      print(f"Processed {nThrowsProcessed} throws")

    #Check if primary_steps_arr is empty, break
    if not primary_steps_arr.shape[0]==0:
      if monoMode:
        #Add event to our buffer of events to process
        throwBuffer.append((primary_steps_arr,cascades_arr,initialEnergy_eV))
        nCascadesInBuffer += cascades_arr.shape[0]
      else:
        #Only buffer throws with at least one step chosen in pass 1, along with those steps
        ionNum = int(primary_steps_arr["ionNum"][0])
        if ionNum in selected:
          throwBuffer.append((primary_steps_arr,cascades_arr,initialEnergy_eV,selected[ionNum]))
          nCascadesInBuffer += cascades_arr.shape[0]


    #If we reached the threshold of events to process, process them
    if nCascadesInBuffer >= maxCascadesToHold or EOF:
      with mp.Pool(processes=nCores) as pool:
        if monoMode:
          primaries_results = [parserUtils.formOneEvent(t) for t in throwBuffer]
        else:
          #Bins already full before this chunk, so workers skip building entries that would be discarded
          primaries_results = tqdm.tqdm(pool.map(parserUtils.processThrow,throwBuffer,chunksize=10))

      #Write output
      if outputFileType=="root":
        for res in primaries_results:
          parserUtils.fillTree(tree,branches,res,bin_edges,counts_per_bin,maxEntriesPerBin)
      else:
        for res in primaries_results:
          nEventsWritten = parserUtils.fillh5(branches,res,bin_edges,counts_per_bin,maxEntriesPerBin,nEventsWritten) 

      #Clear buffers
      nCascadesInBuffer=0
      throwBuffer.clear()
      
  runTime_sec = time.time() - startTime
  print(f"Parsing took {runTime_sec:.1f} seconds for {nThrowsProcessed} throws, with a rate of {nThrowsProcessed/runTime_sec:.3g} throws/sec")
  print(f"Output contains {int(np.sum(counts_per_bin))} out of max of {int(nBins*maxEntriesPerBin)} events\n")

  inpFile.close()

  if outputFileType=="root":
    tree.Write("trimTree",ROOT.TObject.kOverwrite)
    outputFile.Close()
  else:
    #Resize
    for d in branches:
      d.resize((nEventsWritten,))
    outputFile.close()

if __name__ == "__main__":
  main()