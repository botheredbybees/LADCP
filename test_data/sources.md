For LADCP specifically, there are a few excellent sources where you can get **both raw and processed** data (plus ancillary CTD/SADCP) to test a Python toolkit.

## Best all‑round source: GO‑SHIP / NCEI

1. **GO‑SHIP LADCP portal (processed profiles + figures)**  
   - Site: GO‑SHIP LADCP viewer at UH. [currents.soest.hawaii](https://currents.soest.hawaii.edu/go-ship/ladcp/)
   - What you get:  
     - Processed full‑depth profiles for many WOCE/CLIVAR/GO‑SHIP cruises.  
     - Per‑station plots, diagnostics tables, and NetCDF/Matlab/ASCII downloads.  
   - How it helps:  
     - Great for validating that your Python pipeline reproduces velocities and diagnostics for specific stations.  
     - Good “targets” to aim at before touching raw data.  

2. **NCEI GO‑SHIP LADCP datasets (raw + processed + ancillary)**  
   - Dataset overview: NCEI “GOSHIP‑LADCP” collection. [ncei.noaa](https://www.ncei.noaa.gov/metadata/granule/geoportal/rest/metadata/item/GOSHIP-LADCP.0221195/html)
   - Data structure: each dataset includes:  
     - Level‑0: raw LADCP (up/down cast) + CTD, navigation, shipboard ADCP. [accession.nodc.noaa](https://accession.nodc.noaa.gov/WOCE-LADCP)
     - Level‑1: processed LADCP (down, up, averaged) + ancillary. [accession.nodc.noaa](https://accession.nodc.noaa.gov/WOCE-LADCP)
     - Level‑2: science‑ready subsets of selected parameters. [accession.nodc.noaa](https://accession.nodc.noaa.gov/WOCE-LADCP)
   - How it helps:  
     - Exactly what you asked for: **paired raw and processed** data plus CTD and navigation for end‑to‑end testing.  
     - Ideal for checking file handling, transforms, inversion, etc.

3. **WOCE/CLIVAR archive index (cruise‑level LADCP packages)**  
   - UH LADCP data page: lists WOCE/CLIVAR cruises and points to NCEI. [currents.soest.hawaii](https://currents.soest.hawaii.edu/clivar/ladcp/)
   - Example: CLIVAR P02 cruise report describes a directory layout including `raw`, `CTD`, `SADCP`, `processed`, and `processed_noedit` for each cruise. [ldeo.columbia](https://www.ldeo.columbia.edu/~bhuber/LADCP/refs/reports/CLIVAR_PO2_Cruise_Report.pdf)
   - How it helps:  
     - Gives you “canonical” cruise structures you can mirror in your tests.  
     - `processed_noedit` vs. `processed` is perfect for exploring editing/QA decisions.

## Other useful public datasets

4. **Research Data Australia – Aurora Australis LADCP**  
   - Dataset: “LADCP current velocity data for CTD stations from the Australis 2006” (or similar). [researchdata.edu](https://researchdata.edu.au/ladcp-current-velocity-australis-2006/700644)
   - Notes: upward and downward `.adp` files, processed with MATLAB software. [researchdata.edu](https://researchdata.edu.au/ladcp-current-velocity-australis-2006/700644)
   - How it helps:  
     - Australian context, with documented processing; good to see how another group structured things.

5. **Manual / best‑practice cross‑checks**  
   - “A Manual for Acquiring Lowered Doppler Current Profiler (LADCP) Data” in Ocean Best Practices gives context and references to public software/datasets. [repository.oceanbestpractices](https://repository.oceanbestpractices.org/handle/11329/375)
   - Not a dataset, but useful for understanding how the raw/ancillary streams are expected to look.

## Where to start, concretely

If you want a minimal, realistic test set for a future Python pipeline:

1. Pick one GO‑SHIP cruise (e.g. a well‑documented P02 occupation) from the GO‑SHIP LADCP viewer. [currents.soest.hawaii](https://currents.soest.hawaii.edu/go-ship/ladcp/)
2. Grab the matching raw+processed package for that cruise from NCEI’s GOSHIP‑LADCP collection. [ncei.noaa](https://www.ncei.noaa.gov/metadata/granule/geoportal/rest/metadata/item/GOSHIP-LADCP.0221195/html)
3. Use the CLIVAR/WOCE cruise report to understand the directory conventions (`raw`, `CTD`, `SADCP`, `processed`). [ldeo.columbia](https://www.ldeo.columbia.edu/~bhuber/LADCP/refs/reports/CLIVAR_PO2_Cruise_Report.pdf)

That gives you a **closed system**:  
- Raw LADCP + CTD + navigation + SADCP.  
- Official processed outputs and diagnostics as your benchmark.  

Would you prefer something closer to your historical region (e.g. Indian/Southern Ocean sections) or are you happy to grab any well‑documented GO‑SHIP line as a first test set?

---

## Task 1 archive inspection (2026-06-20)

Three tgz archives were inspected in `test_data/cruise_data/`:

1. **processed_uv_20181105.tgz** (269 MB)
   - Contains: MATLAB files (001.mat – 030.mat), ASCII text files, and diagnostic PDFs (001_01.pdf – 030_14.pdf)
   - Raw PD0 files: NOT FOUND

2. **processed_uv_netcdf_20181105.tgz** (11 MB)
   - Contains: NetCDF files (001.nc – 030.nc)
   - Raw PD0 files: NOT FOUND

3. **processed_w_20181230.tgz** (3.0 MB)
   - Contains: Vertical velocity NetCDF profiles and PDFs (e.g., 001_VKEprof.nc, 001_prof.nc, 001_VKE.pdf)
   - Raw PD0 files: NOT FOUND

**Conclusion:** These archives contain **only processed outputs** (MATLAB, NetCDF, PDF) from cruise I7N (2018 Indian Ocean). Raw PD0 binary files (002DL000.000, 002UL000.000) are **not present** in any archive. Unit tests do not require raw files and will proceed with mock/synthetic data as needed.

---

## Where the test files come from (re-fetched 2026-09-25)

Everything the unit/integration tests read is public and is fetched by
`scripts/fetch-test-data.sh` (processed reference NetCDFs) and
`scripts/fetch-test-data.sh --raw` (raw level-0 files, ~390 MB download).
Paths below are relative to `test_data/`. With all files present the suite
runs with no skips (264 passed, 2026-09-25).

**NCEI hosts.** NCEI archive URLs are given for both hosts. The canonical host
`https://www.ncei.noaa.gov/data/oceans/archive/<arcNNNN/accession path>` was
not responding on 2026-09-25 (connections stall or return 503). The legacy mirror
`https://www.nodc.noaa.gov/archive/<same arcNNNN/accession path>` serves
identical files. The fetch script tries NCEI first with short timeouts, then
the mirror. Directory listings on the mirror are slow; request files directly.

### Processed LDEO_IX reference outputs (default fetch)

UH SOEST GO-SHIP LADCP site, A.M. Thurnherr's LDEO_IX processing
(`https://currents.soest.hawaii.edu/go-ship/ladcp_rst_2015-2018/`):

| local path | source |
|---|---|
| `2015_P16N/processed_uv/*.nc`, `2015_P16N/003.nc` | `_downloads/ba7487859357d23a3318427706395446/processed_uv_netcdf_20170330.tgz` |
| `2018_I7N/processed_uv/*.nc`, `data/002.nc` | `_downloads/460a77c9dd03bff5121928ef544c708d/processed_uv_netcdf_20181105.tgz` |
| `2018_S4P/processed_uv/*.nc`, `2018_S4P/001.nc` | `_downloads/3b2a171cc38f190722fc9e2c66a02ccc/processed_uv_netcdf_20181030.tgz` |

### Raw files (`--raw`)

**I7N 2018** (RB1803), NCEI accession **0222105** (GOSHIP-LADCP.0222105),
archive path `arc0163/0222105/1.1/data/0-data/2018_I07N/raw-level0/`:

| local path | archive sub-path | size | sha256 (first 16) |
|---|---|---|---|
| `raw/002DL000.000` | `LADCP_raw/002/002DL000.000` | 7392216 | e63859fc3f189a94 |
| `raw/002UL000.000` | `LADCP_raw/002/002UL000.000` | 7393698 | 922b079dcfb8bdf1 |

e.g. https://www.nodc.noaa.gov/archive/arc0163/0222105/1.1/data/0-data/2018_I07N/raw-level0/LADCP_raw/002/002DL000.000

The I7N cast-002 tests (`tests/integration/test_pd0_cast002.py`) read only the PD0 files; no CTD file.

**P16N 2015** (RB1503), NCEI accession **0221195** (GOSHIP-LADCP.0221195),
archive path `arc0162/0221195/1.1/data/0-data/2015_P16N/2015_P16N/raw-level0/`
(note the doubled `2015_P16N/`):

| local path | archive sub-path | size | sha256 (first 16) |
|---|---|---|---|
| `2015_P16N/003DL000.000` | `LADCP_raw/003/003DL000.000` | 6646770 | 1b7b19f70dd67d1c |
| `2015_P16N/003UL000.000` | `LADCP_raw/003/003UL000.000` | 6645288 | 0ce2f5cca68a6a2b |
| `2015_P16N/003_01.cnv` | `CTD_24Hz/003_01.cnv` | 8612257 | b76bca055312c718 |
| `2015_P16N/2015_P16N_leg1_os75nb_short.nc` | `SADCP_data/2015_P16N_leg1_os75nb_short.nc` | 9272252 | 099f81d70b6f73d8 |

e.g. https://www.nodc.noaa.gov/archive/arc0162/0221195/1.1/data/0-data/2015_P16N/2015_P16N/raw-level0/LADCP_raw/003/003DL000.000

`2015_P16N/sadcp_003.npz` is derived, not downloaded. The fetch script runs
`scripts/generate_sadcp_fixture.py` (with `TEST_DATA_DIR` set to the target) once
the leg-1 OS75 file is present. The script averages the OS75 profiles over the
cast-003 time window. Expect 49 records and 45 depth bins, 29–733 m.

**S4P 2018** (NBP1802, CCHDO expocode 320620180309). NCEI's GO-SHIP LADCP
accession for this cruise is **0221918** (`arc0163/0221918/.../2018_S04P/raw-level0/`).
It contains the LADCP PD0, 24 Hz `.cnv` CTD and an **os38nb** SADCP file, but not
the SBE `.hex`/`.XMLCON` or the os75nb SADCP the tests use. Those come from:

| local path | source | size | sha256 (first 16) |
|---|---|---|---|
| `2018_S4P/CTD/00101.hex`, `00101.XMLCON` | CCHDO, cruise 320620180309, "s04p_original_acquisition_hex_xmlcon.7z" (311.8 MB): https://cchdo.ucsd.edu/data/43204/s04p_original_acquisition_hex_xmlcon.7z (redirects to a signed Cloudflare R2 URL) | 15045767 / 9600 | 0929ec766f0b4e59 / 804e6ef7a38fff33 |
| `2018_S4P/SADCP/os75nb/contour/os75nb_short.nc` | UH GO-SHIP SADCP site: https://currents.soest.hawaii.edu/go-ship/sadcp-moliweb-2018/adcp_nc/nbp1802_os75nb.nc | 17761168 | 00b273eab4faebbc |

The fetch script extracts only `00101.hex` and `00101.XMLCON` from the 7z
(`7z e ... -r 00101.hex 00101.XMLCON`, needs p7zip) and then deletes the
archive. `nbp1802_os75nb.nc` is the UHDAS `contour/os75nb_short.nc` product
under its public name. It is not trimmed. It has 17 722 time steps × 60 depth
cells, `pycurrents` history "Created: 2019-01-14", which matches the file
described in CLAUDE.md. It is saved under the name the
tests expect.

### Not fetched by `--raw`

- Bulk-validation raw sets (all I7N 2018 casts; A16N 2013 casts 001–095, NCEI
  accession 0205839, `arc0147/...`): see `docs/validation/BULK_VALIDATION_BRIEF.md`
  (~6.7 GB). No unit/integration test needs them.
- `2018_S4P/CTD/320620180309_ctd.nc` (CCHDO https://cchdo.ucsd.edu/data/41814/320620180309_ctd.nc)
  and the full S4P `processed_uv` .mat set: mentioned in CLAUDE.md but not read by any test.
