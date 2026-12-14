GENERAL INFORMATION

Title of Dataset: An Improved Method for Correcting Empirical Model Densities During Geomagnetic Storms Using Satellite Orbit Data

Dataset Contact(s): Henry Christiansen, hennyc@umich.edu

First author information
Name: Henry Christiansen
ORCID: 0009-0007-3085-6191
Institution: University of Michigan
Email: hennyc@umich.edu

Second author information
Name: Aaron Ridley
ORCID: 0000-0001-6933-8534
Institution: University of Michigan
Email: ridley@umich.edu

- Date of data collection: 2025-03 - 2026-12
- Geographic location of data collection: Ann Arbor, MI
- Funder information: This work was supported by The Space Weather Operational Readiness Development (SWORD), a NASA Space Weather Center of Excellence under grant 80NSSC23M0192


SHARING/ACCESS INFORMATION

- Licenses/restrictions placed on the data: Open Access
- Links to publications that cite or use the data: [under review] Christiansen, H. A. & Ridley, A. J. (2026). An Improved Method for Correcting Empirical Model Densities During Geomagnetic Storms Using Satellite Orbit Data
- Links to other publicly accessible locations of the data: N/A
- Links/relationships to ancillary datasets: Brandt, D. A., Bussy-Virat, C. D., & Ridley, A. J. (2020). A Simple Method for Correcting Empirical Model Densities During Geomagnetic Storms Using Satellite Orbit Data. University of Michigan, Deep Blue - https://hdl.handle.net/2027.42/163957
- Recommended citation for this dataset: Christiansen, H. A., Ridley, A. J. An Improved Method for Correcting Empirical Model Densities During Geomagnetic Storms Using Satellite Orbit Data [Data set], University of Michigan - Deep Blue Data. https://doi.org/10.7302/zsjn-bj77



KEY POINTS

- Publicly available TLE data from the increasing number of spacecraft in orbit can be used to improve thermospheric density estimates
- A simple algorithm corrects the NRLMSISE-00 empirical model by adjusting the solar flux and geomagnetic index inputs
- This technique is validated against current models and Swarm GPS-derived densities during a number of geomagnetic quiet and active times



RESEARCH OVERVIEW

Many atmospheric models are unable to produce the significant increase and subsequent
recovery in the neutral density observed during geomagnetic storms. Inaccuracy of the density during
these periods translates to errors in orbit propagation that reduce the accuracy of any resulting orbit
predictions. With more spacecraft than ever in orbit, a significant amount of ephemeris in the form of
two-line element sets (TLEs) are available. We present an enhanced, restructured upgrade to the
Multifaceted Optimization Algorithm (MOA) described in Brandt et al. (2020), a simple method that
corrects model densities by minimizing the error between a modeled trajectory and a set of TLEs. MOA
utilizes ephemeris from more objects and is based on NASA's GMAT orbit propagator. The algorithm first
estimates a representative ballistic coefficient during the quiet time prior to each storm and then estimates
modifications to the inputs of the NRLMSISE-00 empirical density model to minimize the difference
between the modeled and TLE-derived rate of change in the semi-major axis for each spacecraft. MOA
associates the corresponding adjustments to F10.7 and 3-hr ap found for each spacecraft with the TLE
epoch directly instead of using linear interpolation. The median of these modifications across all spacecraft
for each storm are subsequently applied to NRLMSISE-00. For validation, MOA results were systematically
compared to Swarm-derived mass densities across multiple large and small geomagnetic storms that
occurred during 2023 and 2024. The driver modifications produce significant improvement in the orbit-
averaged neutral densities for each geomagnetic storm compared to the unchanged NRLMSISE-00 inputs.



METHODOLOGY

IACUC protocol number(s): N/A
IRB approval/exemption number(s): N/A
Other ethical board approval number(s): N/A

Brief description of methods used for the collection/generation of data:
The data is a collection of computer python scripts that run the Multifaceted Optimization Algorithm which was coded by hand.
MOA runs in two stages for each storm (a 10-day window):
  1. MOPT (Mass/ballistic-coefficient OPTimization). Using TLEs from the 20 days preceding the storm window
     (geomagnetically quiet), spacecraft are filtered (SMA between 6728 and 6828 km, decaying SMA, and within a
     sigma bound of the median normalized dSMA/dt curve). A GMAT propagation is then run for each remaining
     spacecraft and its mass is varied (bounded scalar minimization) until the modeled rate of change of the
     semi-major axis matches the TLE-derived rate (RMS error). The eight CYGNSS spacecraft (NORAD IDs 41884-41891),
     whose ballistic coefficient is known (0.0130), are processed the same way and used to compute a scale factor
     that removes the bias in the estimated ballistic coefficients. Output: MOPT_OUTPUT.txt.
  2. FOPT (F10.7 / Ap OPTimization). For each spacecraft, GMAT is run over the storm window with its MOPT
     ballistic coefficient. The daily F10.7 values (10) and the 3-hr ap values (80) in a copy of the GMAT space
     weather file are iteratively adjusted to minimize the difference between the modeled and TLE-derived dSMA/dt.
     The adjustments for each spacecraft are saved, and the median across all spacecraft (plus mean, weighted
     mean, and 25th/75th percentile versions) is written to modified space weather files (WEATHER*.txt) that can
     be used to run NRLMSISE-00 with corrected inputs.
  3. Validation. The corrected and unchanged space weather files are used to run NRLMSISE-00 along the Swarm A and
     B orbit tracks, orbit-averaged, and compared with Swarm GPS-derived densities.

Methods for processing the data:
TLE data (Space-Track "gp_history" class) are filtered by date, sorted chronologically, and de-duplicated (epochs
closer than 5 s removed); spacecraft with fewer than 5 TLEs are discarded. dSMA/dt is computed from consecutive TLEs and
smoothed with an interpolating spline. Orbit averages of GMAT output (every 5 orbits in MOPT) and of NRLMSISE-00/Swarm
densities (using argument-of-latitude wraps) are used for comparison. Validation statistics are the mean absolute
percentage error (MAPE) and the observation/model ratio.

Instrument- or software-specific information needed to interpret the data:
The data processing and analysis scripts were developed using Python 3.12. The scripts utilize the NumPy and SciPy libraries for numerical computations, data processing, and scientific analysis. Additional Python packages include Matplotlib for data visualization, Pandas for data manipulation, tqdm for progress bars, pymsis for NRLMSISE-00 (and NRLMSIS 2.x) calls, and JSON and datetime (standard Python libraries) for data handling and time conversions. All required packages must be installed in a Python 3.12 environment to execute the scripts.
Orbit propagation uses NASA's General Mission Analysis Tool (GMAT) R2026a through its Python API (gmatpy). Optional
MSISE-90 comparisons require gfortran and the MSISE-90 Fortran source (msise90_sub.for, not included).


DATA & CODE FILE OVERVIEW

File List:

- Multifaceted-Optimization-Algorithm.zip: Contains

  README.md                      Short setup/usage guide for MOA

  src/    (core MOA code)
    run_moa.py                   Driver. Downloads TLEs from Space-Track, then runs MOPT and FOPT.
    load_gmat.py                 Loads the GMAT Python API (gmatpy) from the GMAT install folder.
    mopt.py                      Stage 1 (MOPT): spacecraft filtering and ballistic coefficient estimation.
    mopt.script                  GMAT script template used by mopt.py (placeholders replaced at run time).
    fopt.py                      Stage 2 (FOPT): F10.7 and ap adjustments, modified space weather files, plots.
    fopt.script                  GMAT script template used by fopt.py (placeholders replaced at run time).

  validation/    (comparison against Swarm and plotting)
    run_msis.py                  Runs NRLMSISE-00 (original and MOA-corrected inputs) along Swarm A/B tracks,
                                 computes orbit averages, MAPE and O/C statistics, and saves a plot.
    visualizer.py                Runs MSIS (unmodified inputs) along Swarm tracks and plots orbit-averaged
                                 density vs. Swarm only.
    special_chart.py             Produces the combined multi-panel figure (F10.7/ap adjustments, Swarm A and B
                                 densities).
    prop_comparison.py           Propagates a CYGNSS spacecraft in GMAT with original and MOA-corrected space
                                 weather and compares the SMA with the TLEs.
    msis_starter.script          GMAT script template used by prop_comparison.py (CYGNSS propagation,
                                 NRLMSISE-00, outputs time, SMA, density, AOP, TA).
    msis_main.f90                Fortran driver for the MSISE-90 model (called by run_msis.py/visualizer.py).

- Relationship between files, if important:
  run_moa.py -> mopt.py -> fopt.py (run in this order; run_moa.py calls them automatically). mopt.py and fopt.py
  both import load_gmat.py and fill in their .script templates. The validation scripts use the outputs of
  run_moa.py (DATES.txt, WEATHER*.txt, fopt_adjustments.npy) plus Swarm density files.

- Expected input and output files for code:
  Inputs (all created in <data_folder_path>/<event-name>/ unless noted):
    DATES.txt                   MOPT and FOPT date ranges (written by run_moa.py).
    TLE_DATA_MOPT.json          TLEs (OMM/JSON) for the 20 quiet days before the storm window.
    TLE_DATA_FOPT.json          TLEs for the 10-day storm window.
    CYGNSS.json                 TLEs for the 8 CYGNSS spacecraft (reference ballistic coefficient).
    SpaceWeather-All-v1.2.txt   CSSI space weather file, shipped with GMAT (data/atmosphere/earth/).
    DENSITY_DATA/SWARMA.txt, SWARMB.txt   Swarm A/B GPS-derived densities (validation only; user must supply,
                                see ESA Swarm thermospheric density products).
  Outputs:
    MOPT_OUTPUT.txt             "NORAD_ID,mass_kg" for each spacecraft that converged.
    WEATHER.txt                 Space weather file with median-adjusted F10.7 and ap (the main MOA result).
    WEATHER_MEAN.txt, WEATHER_WEIGHT_MEAN.txt, WEATHER_MEAN_UPPER.txt, WEATHER_MEAN_LOWER.txt
                                Alternate aggregations of the per-spacecraft adjustments (mean, error-weighted
                                mean, 75th and 25th percentile).
    Results/fopt_adjustments.npy  Array [spacecraft x 90] of per-spacecraft adjustments (10 F10.7 + 80 ap).
    Results/filter.png, mopt_cygnss.png, splines.png, fopt_ap.png, fopt_f10.png, fopt_convergence.png, errors.png
                                Diagnostic figures.
    Results/swarm{A|B}.png, swarm{A|B}_results.txt   Validation figure and statistics (run_msis.py).

- Additional related data collected that was not included in the current data package:
  Raw TLE downloads from Space-Track.org (not redistributable under Space-Track terms; re-create with run_moa.py),
  Swarm A/B density data, and the output folders for each storm studied (2023-2024 events).


DATA-SPECIFIC INFORMATION FOR: Multifaceted-Optimization-Algorithm.zip (code files)

- Number of variables: N/A (code package)
- Number of cases/rows: N/A
- Variable List: key data products produced by the code:
    MOPT_OUTPUT.txt  col 1: NORAD catalog ID; col 2: estimated mass (kg) used as the ballistic coefficient
                     proxy with Cd = 1 and drag area = 1 m^2 (so ballistic coefficient = 1/mass, m^2/kg)
    fopt_adjustments.npy  columns 0-9: daily F10.7 (sfu) for each day of the 10-day window;
                     columns 10-89: 3-hr ap (nT-equivalent index units) for the 80 3-hr periods in the window
    WEATHER*.txt     CSSI-format space weather files (F10.7 in sfu, 3-hr ap) with modified values
    DENSITY          Swarm / model densities in kg/m^3
- Missing data codes: NaN is used in density arrays where Swarm data are absent for a 30-s time step.
  Spacecraft whose optimization does not converge are dropped, not coded.
- Specialized formats or other abbreviations used:
    MOA   Multifaceted Optimization Algorithm
    MOPT  Mass (ballistic coefficient) Optimization        FOPT  F10.7/ap Optimization
    TLE   Two-line element set      SMA  Semi-major axis     dSMA  Rate of change of SMA
    GMAT  General Mission Analysis Tool   OMM  Orbit Mean-elements Message (JSON from Space-Track)
    O/C   Observed-to-calculated density ratio   MAPE  Mean absolute percentage error
- Link to GitHub repository with relevant code: [add GitHub URL for the MOA repository]



SOFTWARE INFORMATION

INSTALLATION

- Step-by-step instructions:
    (1) Download the latest version of GMAT from https://sourceforge.net/projects/gmat/files/GMAT/GMAT-R2026a/
    (2) Enter the GMAT install directory and the api folder and run BuildApiStartupFile.py
    (3) Download the MOA src folder from GitHub (or unzip Multifaceted-Optimization-Algorithm.zip)
    (4) Create a 'data' folder in the same directory as the downloaded src folder
    (5) Modify load_gmat.py in the src folder to include the correct filepath to the GMAT install folder (GmatInstall)
    (6) Modify run_moa.py to include the correct filepath to the output data folder (data_folder_path), the src folder
        (src_folder_path), and the GMAT install folder (gmat_path)
    (7) Create an account with Space-Track.org and modify run_moa.py with your username (st_usr) and password (st_pswrd)
    (8) For validation: edit the hard-coded paths (e.g., /home/hennyc/...) at the top of the main block of the
        validation scripts to match your system, and place Swarm density files in <data>/<event>/DENSITY_DATA/
- System requirements: Linux (developed and run on Linux x64; GMAT-R2026a-Linux-x64), curl available on the command
  line, internet access (Space-Track), multi-core CPU recommended (MOPT and FOPT use multiprocessing Pool with all
  cores). gfortran only if MSISE-90 comparisons are desired.
- Required libraries, packages, modules: Python 3.12; numpy, scipy, pandas, matplotlib, tqdm, pymsis; standard library
  modules json, datetime, argparse, subprocess, multiprocessing, tempfile, shutil, re, collections. GMAT R2026a
  (gmatpy). Generate exact versions with "pip freeze > requirements.txt" in your environment.
- Setup requirements: GMAT API startup file (api_startup_file.txt, from step 2); edited paths in load_gmat.py and
  run_moa.py; Space-Track credentials; a 'Results' folder is created automatically per event. The GMAT scripts
  (mopt.script, fopt.script) reference 'SpaceWeather-All-v1.2.txt' in the GMAT data folder; this must exist.
- Known issues:
    * Space-Track credentials are stored in plain text in run_moa.py; do not commit them to a public repository.
    * mopt.py and fopt.py rewrite the atmosphere model name inside their .script template files in place.
    * The validation scripts contain hard-coded absolute paths and must be edited before use.
    * Only NRLMSISE00 and MSISE90 are accepted by mopt.py/fopt.py.
    * Running MOPT writes temporary GMAT files to ./temp in the current working directory.


USAGE

- Step-by-step instructions:
    1. Complete the installation steps above.
    2. Run MOA:   python run_moa.py <event-name> <start-date> <end-date>
         e.g.     python run_moa.py OCT_2024 2024-10-07 2024-10-17
       Only 10-day windows are accepted. Add --split to download the 20-day quiet-time TLE request in two 10-day
       halves (useful if Space-Track limits the size of a single query).
    3. run_moa.py logs in to Space-Track, downloads the TLEs, and writes DATES.txt. On the first run it executes MOPT
       (producing MOPT_OUTPUT.txt). Run run_moa.py again with the same arguments to download TLEs for only the
       converged spacecraft and execute FOPT, which writes the modified WEATHER*.txt files and figures in
       <data_folder_path>/<event-name>/ and its Results/ subfolder.
         (Note: the quiet-time period is the 20 days before start-date; the optimization window is start-date to end-date.)
    4. (Optional) Validate against Swarm, from the validation folder:
         python run_msis.py <event-name> <A|B> NRLMSISE00
         python special_chart.py <event-name> NRLMSISE00
         python prop_comparison.py <event-name>            (CYGNSS SMA propagation comparison)
         python visualizer.py <event-name> <A|B> NRLMSISE00 (unmodified MSIS vs Swarm only)
  Expected output: orbit-averaged density plot and a results text file listing MAPE and O/C statistics for
  NRLMSISE-00 and MOA relative to Swarm; MOA should reduce the error relative to the unchanged NRLMSISE-00 inputs.
- Usage examples: see step 2 above. Example figures are written to <data>/<event>/Results/.
- Known limitations:
    * Designed for low-Earth-orbit spacecraft with SMA between 6728 and 6828 km (roughly 350-450 km altitude).
    * Requires at least 5 TLEs per spacecraft in each period; sparse or noisy TLEs are excluded.
    * Each run covers exactly 10 days of storm time; the quiet-time estimate uses the 20 days beforehand, and a
      storm in the quiet-time window will bias the ballistic coefficients.
    * Corrections are driver (F10.7 and ap) modifications to NRLMSISE-00, so they cannot fix errors that are not
      representable through those inputs.
    * Ap is adjusted in the range 0-400 and F10.7 in 60-400 sfu.
    * Space-Track download limits may require waiting between queries.
    * No automated tests are included.


CODE HEADERS

Each script contains its own header; the files written by the author carry:

############################################################################

File: (see each script)
Code Creator: Henry Christiansen
Contact: hennyc@umich.edu
Date executed: [YYYY-MM-DD]
Code License: [add, e.g., MIT or CC0]

Operating System (and version as well as bit number if appropriate) executed on: Linux x64

Software Version: Python 3.12; GMAT R2026a

Libraries/Dependencies:
numpy: [version]
scipy: [version]
pandas: [version]
matplotlib: [version]
tqdm: [version]
pymsis: [version]

Data File Inputs:
Space-Track gp_history JSON files (TLE_DATA_MOPT.json, TLE_DATA_FOPT.json, CYGNSS.json), DATES.txt,
SpaceWeather-All-v1.2.txt (CSSI), Swarm A/B density text files (validation).

Outputs:
MOPT_OUTPUT.txt, WEATHER*.txt, Results/fopt_adjustments.npy, Results/*.png, Results/swarm{A|B}_results.txt

To Cite Data: Christiansen, H. A., Ridley, A. J. (2026). An Improved Method for Correcting Empirical Model Densities During Geomagnetic Storms Using Satellite Orbit Data [Data set], University of Michigan - Deep Blue Data. https://doi.org/10.7302/zsjn-bj77

Description: Runs the Multifaceted Optimization Algorithm (MOA) to determine ballistic coefficients and
F10.7/ap adjustments from TLE data that correct NRLMSISE-00 densities during geomagnetic storms.

Related Publications: Christiansen, H. A. & Ridley, A. J. (2026), under review; Brandt, D. A., Bussy-Virat, C. D., &
Ridley, A. J. (2020), https://hdl.handle.net/2027.42/163957

###########################################################################
