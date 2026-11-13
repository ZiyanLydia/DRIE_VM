"""From the raw dataset to the files in data/features.

The raw dataset: Sayyed, Seifert, Zieger et al., "A Multi-Model Dataset for BOSCH Plasma-Etching: Optical Emission
Spectra, Process Parameters, and Wafer Measurements for Data-Driven Plasma Modeling", Zenodo, 2025
(doi:10.5281/zenodo.17122442, CC BY 4.0). It is not part of the repository: point DRIE_RAW at the folder that holds
the downloaded files, or link it to data/raw.

Modules, in the order the build uses them (prep/build_data.py runs them all):
  raw      reading the raw files: process traces, lot table, the two depth files, the site table, optical-emission
           frames and their time stamps; the testing-lot guard
  cycles   splitting each run into Bosch cycles and each cycle into deposition, breakthrough and main etch, from the
           two gas-flow readbacks; lead-in etch seconds and failed strikes
  process  one mean and one standard deviation per process signal, cycle and step (the per-cycle process features)
  oes      cleaning and aligning the optical-emission frames, then emission-line features per cycle and step
  maps     the 89-site Si depth maps (two single-site measurement errors replaced), the 9-point depths
  signals  every cycle of every process signal resampled to 30 points (input of the functional PCA)
"""
