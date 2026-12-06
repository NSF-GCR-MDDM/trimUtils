import sys
import gzip
import multiprocessing as mp
import tqdm
import numpy as np
import os
import array
import h5py
import parserUtils
import collections
import time

#Usage: python3 <input filename> <output filename>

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
  blockSize_bytes = 64*1024*1024 #Decompressed text handed to each worker per block
  maxBlocksInFlight = 2*nCores #Blocks read ahead of writing, this bounds RAM usage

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

  #Reopen in binary for block reading. Header info above is read as text
  inpFile.close()
  if inpFileName.endswith(".gz"):
    inpFile = gzip.open(inpFileName, "rb")
  else:
    inpFile = open(inpFileName, "rb")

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
  nThrowsProcessed = 0
  nEventsWritten = 0
  blocks = parserUtils.read_throw_blocks(inpFile,blockSize_bytes)
  pending = collections.deque() #Submitted blocks, oldest first
  EOF = False
  with mp.Pool(processes=nCores) as pool:
    while not EOF or pending:
      #Submit blocks until we hit the in-flight cap or run out of file
      while not EOF and len(pending) < maxBlocksInFlight:
        block = next(blocks, None)
        if block is None:
          EOF = True
        else:
          pending.append(pool.apply_async(parserUtils.processBlock, ((block,mode,initialEnergy_eV,monoMode),)))

      #Write the oldest block, so bins still fill in throw order
      if pending:
        events, nThrows = pending.popleft().get()
        nThrowsProcessed += nThrows
        print(f"Processed {nThrowsProcessed} throws")

        if outputFileType=="root":
          parserUtils.fillTree(tree,branches,events,bin_edges,counts_per_bin,maxEntriesPerBin)
        else:
          nEventsWritten = parserUtils.fillh5(branches,events,bin_edges,counts_per_bin,maxEntriesPerBin,nEventsWritten)
      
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