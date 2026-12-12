# ColabChem

**English** | [日本語](README.ja.md)

[Homepage (ColabChem)](https://rchibachiba.github.io/ColabChem/en/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24035698.svg)](https://doi.org/10.5281/zenodo.24035698)

| Notebook | What it does | Open |
|---|---|---|
| ColabMLIP Opt | Geometry optimization → DFT single point | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabMLIP_Opt_en.ipynb) |
| ColabMLIP Scan | Relaxed scan (bond length, angle, dihedral) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabMLIP_Scan_en.ipynb) |
| ColabMLIP Conf | Conformer search (high-temperature MD → optimization → the few lowest structures), for example a metal complex with a substrate | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabMLIP_Conf_en.ipynb) |
| ColabMLIP TS | Transition state search (DMF → Sella → DFT single point) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabMLIP_TS_en.ipynb) |
| ColabMLIP Workflow | Optimization → scan → transition state in one session | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabMLIP_Workflow_en.ipynb) |
| ColabDFT SPE | DFT single point only (no MLIP, no token needed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabDFT_SPE_en.ipynb) |
| ColabDFT ESP | DFT single point and 3D view of the electrostatic potential (ESP) (no MLIP, no token needed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabDFT_ESP_en.ipynb) |
| ColabDFT MO | DFT single point and 3D view of molecular orbitals such as HOMO and LUMO (no MLIP, no token needed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabDFT_MO_en.ipynb) |
| ColabDFT Fukui | Fukui functions, Hirshfeld and CM5 charges and conceptual DFT indices from DFT with N and N±1 electrons (no MLIP, no token needed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabDFT_Fukui_en.ipynb) |
| ColabDFT UV | Excited states and UV-vis absorption spectrum by TD-DFT (no MLIP, no token needed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RChibaChiba/ColabChem/blob/main/ColabDFT_UV_en.ipynb) |

Google Colab notebooks for geometry optimization, relaxed scans and transition state searches of molecules with Meta's machine learning potentials (MLIPs: **UMA** by default, also eSEN and AllScAIP). Open a notebook in Colab and choose "Run all". You only need a structure (xyz or Gaussian gjf), the charge and the spin multiplicity.

Each notebook comes in two versions with the same code: the English one (`<name>_en.ipynb`, linked from this README) and the Japanese one (`<name>.ipynb`), which differ only in the explanation at the top. Forms, messages and logs are in English in both; error messages also show a Japanese translation.

<!-- TODO: add a screenshot (e.g. docs/screenshot.png) -->

## Features

- Geometry optimization from an xyz file or a Gaussian input file (.gjf / .com) (LBFGS / BFGS / FIRE)
- The optimization path is also written as a Gaussian log, so GaussView shows each step's structure and the energy profile
- Vibrational analysis to check for imaginary frequencies (also written in the format of Gaussian's freq output, so GaussView can animate the modes)
- Thermochemistry from the frequencies (ZPE, H, S, G; RRHO and Grimme's quasi-RRHO)
- DFT single point at the optimized structure (GPU4PySCF), optionally with an implicit solvent (SMD, IEF-PCM, C-PCM)
- 3D view, energies (eV and Hartree), a convergence plot, and a ZIP of all results to download

- Relaxed scans of a bond length, angle or dihedral, with optimizations before and after the scan ([ColabMLIP Scan](#colabmlip-scan))
- Conformer search, for example of a metal complex with a substrate (high-temperature MD → optimization → the few lowest structures after removing duplicates) ([ColabMLIP Conf](#colabmlip-conf))
- Transition state search from a reactant and a product (DMF → Sella), imaginary frequency check, a simple IRC check, and DFT single points ([ColabMLIP TS](#colabmlip-ts))
- Optimization → scan → transition state in a row, with a single install and model load ([ColabMLIP Workflow](#colabmlip-workflow))
- DFT single point of your own structure as it is ([ColabDFT SPE](#colabdft-spe))
- ESP of your own structure, colored on an electron density isosurface ([ColabDFT ESP](#colabdft-esp))
- Molecular orbitals such as HOMO and LUMO of your own structure, shown as isosurfaces ([ColabDFT MO](#colabdft-mo))
- Fukui functions of your own structure (which atoms electrophiles and nucleophiles attack) and Hirshfeld and CM5 charges ([ColabDFT Fukui](#colabdft-fukui))
- Excited states and UV-vis absorption spectrum of your own structure by TD-DFT ([ColabDFT UV](#colabdft-uv))

Not covered: a real IRC calculation (the simple IRC check in the TS notebook only displaces along the imaginary mode and optimizes), and periodic systems (crystals, surfaces).

## Before you start (first time only)

The model weights, [facebook/UMA](https://huggingface.co/facebook/UMA), require an access request.

1. Create a [Hugging Face](https://huggingface.co/join) account
2. Request access on the [facebook/UMA](https://huggingface.co/facebook/UMA) page and accept the FAIR Chemistry License v1 (wait for approval). To use the eSEN or AllScAIP models, request access on [facebook/OMol25](https://huggingface.co/facebook/OMol25) in the same way
3. Create a token with **Read** permission under [Access Tokens](https://huggingface.co/settings/tokens)
4. Open a notebook in Colab. In the 🔑 (Secrets) panel of the left sidebar, add a secret named `HF_TOKEN` with the token as its value, and turn on "Notebook access"

If you don't add the secret, the notebook shows a token input box before the file selection. The token is not saved in the notebook.

## How to use

1. Open a notebook from its "Open in Colab" badge above
2. Choose **Runtime → Change runtime type** and select **T4 GPU**
3. First time only: add `HF_TOKEN` to the secrets and allow notebook access
4. In "1. Input form", set the output name, charge, spin multiplicity and convergence criterion
5. Choose **Runtime → Run all**
6. A file selection button appears in "2. File selection and checks". Choose an xyz or gjf file. From here on, the install and the calculation run unattended
7. Check the 3D view, the energies and the convergence plot
8. Download the ZIP of the results

For later runs, repeat steps 4–8. The install and the model load are skipped automatically. If you press "Cancel upload" in the file selection, the previous file is used again.

### Input form

| Item | Default | Description |
|---|---|---|
| Output name | `result` | Prefix of the output file names |
| Charge | 0 | Total charge of the molecule |
| Spin multiplicity | 1 | 2S+1. An error if it does not match the parity of the electron count |
| Model | uma-s-1p1 | UMA: uma-s-1p1 / uma-s-1p2 / uma-s-1p2p1 / uma-m-1p1. Trained on OMol25 only: eSEN esen-sm-conserving-all-omol / esen-sm-direct-all-omol / esen-md-direct-all-omol; AllScAIP allscaip-md-conserving-all-omol / allscaip-md-direct-all-omol (see below) |
| Task | omol | Only omol (molecules) in v1 |
| Optimizer | LBFGS | LBFGS / BFGS / FIRE (ASE) |
| Convergence | loose (0.05) | fmax (eV/Å). loose 0.05 / normal 0.02 (about Gaussian's default) / tight 0.001 (about Gaussian's opt=tight) / custom |
| Custom fmax | 0.05 | Used when "custom" is chosen for the convergence |
| Max steps | 500 | |
| Vibrational analysis | Off | If on, checks for imaginary frequencies after the optimization and gives the thermochemistry (ZPE, H, S, G; see [Thermochemistry](#thermochemistry-zpe-h-s-g)) |
| Temperature / standard state | 298.15 K / 1 atm | Conditions of the thermochemistry. 1 atm matches Gaussian's default; 1 mol/L is usual for reactions in solution (only the ΔG of reactions that change the number of molecules changes) |
| DFT single point | Off | Computes the DFT energy at the optimized structure (GPU4PySCF, density fitting). The structure stays the MLIP one; it is not reoptimized with DFT |
| Functional / basis set | B3LYP-D3(BJ) / def2-SVP | The default favors speed. ωB97M-V/def2-TZVPD is the level of theory of the MLIPs' training data (OMol25), but it is slow on a T4 |
| Solvent / solvent model | none (gas phase) / SMD | Implicit solvent for DFT ([Solvent](#solvent-smd-pcm)) |
| DFT time limit | 60 min | Time limit for the DFT single points (total over all structures). When it is exceeded, DFT is skipped and the MLIP results are saved. 0 means no limit ([DFT memory and time](#dft-memory-and-time)) |

An xyz file holds one structure. If it holds several, only the first is used. Examples: [examples/example.xyz](examples/example.xyz) and [examples/example.gjf](examples/example.gjf).

From a Gaussian input file (.gjf / .com / .gjc), **only the structure** is read. The route section (method, basis set, etc.) is ignored, and the charge and multiplicity come from the form (a note is shown if they differ from the gjf). Besides Cartesian coordinates, the reader handles the atom-type lines written by GaussView (`C-CA--0.1`), freeze flags, fragment labels and Z-matrices. Freeze flags (such as `-1`) are only skipped: **atoms are not frozen** in the optimization (all atoms move). If there is a `--Link1--`, the structure of the first job is used.

### Models (UMA, eSEN and AllScAIP)

Besides UMA, every notebook can use the eSEN and AllScAIP models trained on the same OMol25 data (ωB97M-V/def2-TZVPD). eSEN is the architecture UMA is built on. AllScAIP adds attention between all atoms, which helps with long-range interactions (charge separation, ion pairs, large flexible molecules), at a higher cost for many atoms. They handle the same elements (H–Bi) and take the charge and multiplicity from the form in the same way. Their weights are at [facebook/OMol25](https://huggingface.co/facebook/OMol25), which needs its own access request; the token is the same.

| Model | Forces | Use |
|---|---|---|
| esen-sm-conserving-all-omol | Gradient of the energy (conserving) | Recommended eSEN model. Safe for MD (Conf), frequencies and TS searches |
| esen-sm-direct-all-omol | Predicted directly | Faster. Fine for optimizations, but the forces are not exact energy gradients, so MD and Hessians are less reliable |
| esen-md-direct-all-omol | Predicted directly | Larger direct model |
| allscaip-md-conserving-all-omol | Gradient of the energy (conserving) | Recommended AllScAIP model. Safe for MD, frequencies and TS searches |
| allscaip-md-direct-all-omol | Predicted directly | Faster; same caveats as the eSEN direct models |

A warning is shown when a direct model is chosen. Logs, tables and the Gaussian-format outputs name the model that was used.

### Output (contents of the ZIP)

| File | Contents |
|---|---|
| `<output name>_opt.xyz` | Optimized structure. Energy and settings in the comment line |
| `<output name>_opt.log` | All optimization steps in the format of Gaussian's opt output. GaussView shows the path animation and the energy plot |
| `<output name>_traj.xyz` | All optimization steps (multi-structure xyz) |
| `<output name>_log.txt` | Input settings, software versions, energy and fmax of each step |
| `<output name>_freq.txt` | List of frequencies (when vibrational analysis is on) |
| `<output name>_freq.log` | Frequencies, normal modes and thermochemistry (RRHO) in the format of Gaussian's freq output (when vibrational analysis is on) |
| `<output name>_dft.csv` | DFT single point energy (when DFT single point is on) |

## ColabMLIP Scan

[ColabMLIP_Scan_en.ipynb](ColabMLIP_Scan_en.ipynb) runs a relaxed scan: it moves a bond length, angle or dihedral in fixed steps and optimizes the remaining degrees of freedom. It corresponds to the `S` entry of Gaussian's `opt=modredundant`. Setup and usage are the same as for ColabMLIP Opt.

| Item | Default | Description |
|---|---|---|
| `scan_atoms` | `1 2 3 4` | Atom numbers (starting at 1). 2 atoms for a bond length, 3 for an angle, 4 for a dihedral |
| `scan_start` | empty | Start value (Å or degrees). If empty, the value in the input structure (after the optimization, if the pre-scan optimization is on) |
| `scan_n_steps` | 36 | Number of steps. The number of points computed is this plus 1 |
| `scan_step_size` | 10 | Step size (Å or degrees). Negative to go the other way |
| `opt_before_scan` | On | Optimizes the input structure without constraints before the scan |
| `opt_after_scan` | On | Optimizes without constraints after the scan, starting from the first minimum found going back from the last point |
| Convergence | normal (0.02) | Same choices as ColabMLIP Opt; only the default differs |

The optimization after the scan comes back from a scan that overshot and finds the minimum. Bumps smaller than 0.1 kcal/mol and unconverged points are ignored. A note is shown if the energy still decreases at the end of the scan, or if it goes all the way back to the first point.

If you don't know the atom numbers, run once: "5. Prepare the structures" shows a numbered 3D view.

| File | Contents |
|---|---|
| `<output name>_scan.csv` | Target value, measured value, energy, ΔE, fmax, steps and convergence of each point (unconverged points included) |
| `<output name>_scan.xyz` | Optimized structure of each converged point (multi-structure xyz) |
| `<output name>_scan.log` | Final structure of each converged point, in the format of Gaussian's scan output |
| `<output name>_preopt.xyz` / `.log` | Result and path of the optimization before the scan (when on) |
| `<output name>_postopt.xyz` / `.log` | Result and path of the optimization after the scan (when on) |
| `<output name>_log.txt` | Input settings, software versions, energy and fmax of each point and step |

## ColabMLIP Conf

[ColabMLIP_Conf_en.ipynb](ColabMLIP_Conf_en.ipynb) searches for conformers. Give it one structure of a metal complex with the substrate placed on it, and it reports the few conformers lowest in energy (5 by default). Setup and usage are the same as for ColabMLIP Opt. It installs no extra software.

1. Optimize the input structure and read its bonding (which atoms are bonded to which)
2. Run several high-temperature Langevin MD runs and take snapshots at even intervals
3. Optimize the snapshots quickly (fmax 0.1 eV/Å, at most 60 steps), then optimize only the lowest ones fully
4. Drop structures whose bonding changed and duplicates of the same conformer, and sort by energy

There is no setting for whether the substrate is coordinated to the metal or only held by non-covalent interactions. The pairs of atoms bonded in the optimized input structure (closer than 1.25 times the sum of the covalent radii; metal–donor pairs included) are kept as they are. If the substrate is coordinated in the input, the coordination is kept and only the conformation changes; if it is only attached, its position and orientation change too. During the MD, a restraint pulls a bond back only when it stretches too far, and a spherical wall surrounds the whole system (both give zero force within normal thermal motion). The optimizations have no restraints.

| Item | Default | Description |
|---|---|---|
| `n_conformers` | 5 | Number of conformers to report |
| `md_temperature` | 600 | MD temperature (K) |
| `md_time_ps` | 20 | MD time (ps, all MD runs together). The time step is 2 fs, and hydrogen has a mass of 4 during the MD only |
| `n_replicas` | 4 | Number of MD runs, started from the same structure with different velocities |
| `n_snapshots` | 100 | Number of structures taken from the MD at even intervals |
| `n_refine` | 20 | Number of candidates optimized fully after the quick optimization (those within 15 kcal/mol of the lowest) |
| `keep_coordination` | on | Keep the bonds around the metal as in the input structure. When off, pairs that involve a metal are not watched, so structures where a ligand or the substrate has bound to or left the metal are kept as well |
| `random_seed` | 0 | Seed for the MD velocities and random forces |
| Convergence | normal (0.02) | fmax of the full optimization. Same choices as ColabMLIP Opt |
| `run_dft` | off | DFT single points of the reported conformers. Same items as ColabMLIP Opt |

What is discarded, and what counts as a duplicate:

- A structure is discarded if a bond broke (longer than 1.15 times the bonding distance), a new bond formed (shorter than 0.9 times the bonding distance), or a four-coordinate non-metal centre inverted
- Two structures are the same conformer if the RMSD over non-hydrogen atoms after superposition is below 0.25 Å and no atom deviates by 0.7 Å or more
- They are also the same conformer if the energies differ by less than 0.1 kcal/mol and all three moments of inertia agree within 1% (structures that coincide after exchanging atoms, such as a rotated methyl group; mirror-image conformers also become one here)

| File | Contents |
|---|---|
| `<name>_conformers.xyz` | The reported conformers (lowest energy first, multi-structure xyz), superimposed on the first |
| `<name>_conf1.xyz` … | Each conformer on its own |
| `<name>_conformers.csv` | ΔE (kcal/mol), population at 298 K, energies, RMSD to the first, convergence |
| `<name>_ensemble.xyz` | Every conformer left after the full optimization |
| `<name>_input_opt.xyz` | The optimized input structure |
| `<name>_dft.csv` | DFT single point energies (when on) |
| `<name>_log.txt` | Input settings, software versions, the course of the search, the energy of each conformer |

A search by high-temperature MD is not guaranteed to find every conformer. Make `md_time_ps` longer or change `random_seed` and check that the same lowest structure comes out. The results are conformers with the same bonding as the input structure, so for isomers that coordinate differently, run a search from each. The populations are a rough guide from ΔE (electronic energy) among the reported conformers only.

## ColabMLIP TS

[ColabMLIP_TS_en.ipynb](ColabMLIP_TS_en.ipynb) searches for the transition state (TS) of a reaction.

1. **DMF** (direct MaxFlux method, [PyDMF](https://github.com/shin1koda/dmf)) optimizes the reaction path between the reactant and the product, and the highest point on the path becomes the TS guess (the initial path is made with FB-ENM)
2. **Sella** optimizes it to a first-order saddle point. The initial Hessian is a numerical derivative of the MLIP
3. Vibrational analysis checks that there is exactly one imaginary frequency. The TS is displaced slightly along the imaginary mode in both directions and optimized, to check that it falls to structures with the same bonding as the reactant and the product (simple IRC check)
4. **DFT single points** ([GPU4PySCF](https://github.com/pyscf/gpu4pyscf), density fitting) of the reactant, TS and product at the MLIP structures, and the MLIP and DFT activation energies side by side

Give the reactant and the product as two files (xyz or gjf) with **the same atoms in the same order**. The `preopt.xyz` and `postopt.xyz` from a scan work as they are. If you already have a TS guess, choose "TS guess (Sella only)" to skip DMF.

| Item | Default | Description |
|---|---|---|
| `ts_input` | reactant and product (DMF → Sella) | "reactant and product (DMF → Sella)" or "TS guess (Sella only)" |
| `opt_endpoints` | On | Optimizes the reactant and the product before DMF |
| `dmf_nmove` | 5 | Number of points on the path where the energy is computed |
| `dmf_convergence` | middle | DMF convergence (loose / middle / tight) |
| `dmf_max_iter` | 300 | Maximum DMF iterations |
| `ts_exact_hessian` | On | Builds Sella's initial Hessian by numerical differentiation (6N force calls) |
| `check_connection` | On | Simple IRC check |
| `run_thermo` | Off | Also computes the reactant and product frequencies and gives ΔG‡ ([Thermochemistry](#thermochemistry-zpe-h-s-g)). The TS thermochemistry is shown even when off |
| `temperature` / `standard_state` | 298.15 / 1 atm | Temperature (K) and standard state of the thermochemistry |
| `run_dft` | On | DFT single points |
| `dft_functional` / `dft_basis` | B3LYP-D3(BJ) / def2-SVP | The default favors speed. ωB97M-V/def2-TZVPD is the level of theory of the MLIPs' training data (OMol25), but it is slow on a T4 |
| `dft_solvent` / `dft_solvent_model` | none (gas phase) / SMD | Solvent for DFT ([Solvent](#solvent-smd-pcm)) |
| `dft_time_limit` | 60 | Time limit for DFT (minutes, total of reactant, TS and product). 0 means no limit |
| `gaussian_route` | `# opt=(ts,calcfc,noeigentest) freq b3lyp/def2svp empiricaldispersion=gd3bj` | Route line of the Gaussian gjf in the ZIP |

| File | Contents |
|---|---|
| `<output name>_ts.xyz` / `_ts.gjf` | TS structure, and a Gaussian input for a DFT TS optimization |
| `<output name>_ts_opt.log` | Sella optimization path (format of Gaussian's opt=ts) |
| `<output name>_ts_freq.log` / `.txt` | Frequencies and normal modes of the TS (GaussView animates the imaginary mode) |
| `<output name>_dmf_path.xyz` / `.log` / `.csv` | DMF reaction path and energies (GaussView shows the path animation) |
| `<output name>_dmf_init.xyz`, `_ts_guess.xyz` | FB-ENM initial path, highest point of DMF |
| `<output name>_reactant.xyz` / `_product.xyz` | End points (with `_opt.log` when they were optimized) |
| `<output name>_irc_minus.xyz` / `_irc_plus.xyz` | Structures reached by the simple IRC check |
| `<output name>_reactant_freq.log` / `_product_freq.log` (and `.txt`) | Frequencies and thermochemistry of the reactant and product (with `run_thermo` on) |
| `<output name>_dmf_intermediate.xyz` | Structure at a dip of the DMF path (a possible intermediate; only when there is a dip) |
| `<output name>_dft.csv` | DFT single point energies |

If the DMF path has a dip at least 2 kcal/mol below the barriers on both sides, a note says the reaction may be stepwise (through an intermediate). DMF links the reactant and the product with one path, so with an intermediate the TS found is only one of the steps. Then optimize the structure at the dip (`_dmf_intermediate.xyz`) to get the intermediate, and search the TS of each step separately: reactant → intermediate and intermediate → product. For a reaction that forms bonds one at a time, you can also scan that bond in ColabMLIP Scan and start "TS guess (Sella only)" from the highest point.

The TS found is a TS on the MLIP potential energy surface. The DFT single points use the MLIP structures, so finally run a DFT TS optimization and IRC (for example with the gjf). On the first run, the install takes a few minutes longer because IPOPT (cyipopt), needed by DMF, is built.

## ColabMLIP Workflow

Colab gives each notebook its own session (its own machine). If you go ColabMLIP_Opt → ColabMLIP_Scan → ColabMLIP_TS in separate notebooks, you redo the install and the model download each time.

[ColabMLIP_Workflow_en.ipynb](ColabMLIP_Workflow_en.ipynb) runs **optimization → scan → transition state → DFT single points** in a single session. Each stage passes its structures to the next in memory.

- The optimized structure becomes the reactant and the structure optimized after the scan becomes the product for DMF (set `ts_source` to "Sella from the scan maximum" to skip DMF and start from the highest point of the scan)
- To redo only part of the run, edit the form and run from that cell down (**Runtime → Run after**). The install and the model load are skipped
- All stages go into a single ZIP
- After the transition state stage, a plot overlays the DMF path, TS guess, Sella TS and product on the scan's energy curve. The x axis is the scanned coordinate measured in each structure
- DFT single points are off by default (turn on `run_dft`). The time limit `dft_time_limit` and the solvent work as in the TS notebook
- With the vibrational analysis of the optimization stage (`run_vibrations`) on, the thermochemistry is shown. The transition state stage always shows the TS thermochemistry; with `run_thermo` on, it also computes the reactant and product frequencies and gives ΔG‡ (the reactant frequencies from the optimization stage are reused when available)
- The ZIP contains Gaussian gjf files for the TS (`_ts.gjf`, route line `gaussian_route`) and the IRC (`_irc.gjf`, route line `gaussian_irc_route`). Both use the MLIP TS structure

## ColabDFT SPE

[ColabDFT_SPE_en.ipynb](ColabDFT_SPE_en.ipynb) runs only a DFT single point with GPU4PySCF, on the input structure as it is. It does not optimize the structure. It does not use an MLIP, so you don't need the Hugging Face token from [Before you start](#before-you-start-first-time-only), and fairchem is not installed.

| Item | Default | Description |
|---|---|---|
| Charge / spin multiplicity | 0 / 1 | Taken from the form, not from the gjf. Multiplicity 1 uses RKS, others UKS |
| Functional | B3LYP-D3(BJ) | ωB97M-V / B3LYP-D3(BJ) / PBE0-D3(BJ) / M06-2X / r2SCAN-D4 |
| Basis set | def2-SVP | def2-SVP / def2-TZVP / def2-TZVPD |
| Solvent / solvent model | none (gas phase) / SMD | Implicit solvent ([Solvent](#solvent-smd-pcm)) |

If an xyz holds several structures, only the first is computed. Supported elements are H–Rn (atomic numbers 1–86).

| File | Contents |
|---|---|
| `<output name>_spe.xyz` | The computed structure. Energy and settings in the comment line |
| `<output name>_dft.csv` | DFT single point energy |
| `<output name>_log.txt` | Input settings, software versions, results |

## ColabDFT ESP

[ColabDFT_ESP_en.ipynb](ColabDFT_ESP_en.ipynb) runs a DFT single point on the input structure as it is, and shows the electrostatic potential (ESP) colored on an electron density isosurface in 3D. Red is negative, blue is positive. It does not optimize the structure, and needs neither an MLIP nor a token. The charge, multiplicity, functional and basis set items are the same as in [ColabDFT SPE](#colabdft-spe).

| Item | Default | Description |
|---|---|---|
| `input_mode` | file | file: choose an xyz or gjf. draw: draw the structure in an editor (JSME); hydrogens are added and RDKit makes the 3D structure (10 ETKDG conformers optimized with MMFF94, lowest one kept). The structure is not optimized further |
| `isosurface` | 0.002 | Density of the isosurface that is colored (e/Bohr³) |
| `grid_quality` | standard | Grid spacing. coarse 0.5 / standard 0.35 / fine 0.25 Bohr. Made coarser automatically for large molecules |
| `esp_color_range` | 0 | Color range ± (kcal/mol). 0 means automatic. Use the same value when comparing molecules |

| File | Contents |
|---|---|
| `<output name>_esp.cube` | ESP on the grid (a.u.) |
| `<output name>_density.cube` | Electron density on the grid (e/Bohr³). In GaussView, color an isosurface of this with `_esp.cube` |
| `<output name>_spe.xyz` | The computed structure. Energy and settings in the comment line |
| `<output name>_dft.csv` | DFT single point energy |
| `<output name>_log.txt` | Input settings, software versions, results, minimum and maximum ESP on the surface |

## ColabDFT MO

[ColabDFT_MO_en.ipynb](ColabDFT_MO_en.ipynb) runs a DFT single point on the input structure as it is, and shows molecular orbitals (Kohn–Sham orbitals) such as HOMO and LUMO as positive and negative isosurfaces in 3D. Blue is positive, red is negative (the overall sign of an orbital has no meaning, so the colors can swap). An energy level diagram (occupations shown as ↑↓) sits next to the 3D view; click a level to show that orbital. Orbitals not given in the form are computed on click by the Colab runtime (only while it is connected). It also shows the HOMO and LUMO energies, the gap, and a table of the orbital energies near HOMO and LUMO. Only the orbitals given in the form are written as cube files to the ZIP. For open shells, α and β orbitals are shown separately. It does not optimize the structure, and needs neither an MLIP nor a token. The charge, multiplicity, functional and basis set items are the same as in [ColabDFT SPE](#colabdft-spe).

| Item | Default | Description |
|---|---|---|
| `input_mode` | file | file: choose an xyz or gjf. draw: draw the structure in an editor (JSME); hydrogens are added and RDKit makes the 3D structure (10 ETKDG conformers optimized with MMFF94, lowest one kept). The structure is not optimized further |
| `orbitals` | HOMO, LUMO | Orbitals to show, separated by commas. `HOMO-1`, `LUMO+2` and orbital numbers (from 1, lowest energy first) also work. Up to 8 at a time |
| `isovalue` | 0.02 | Isosurface value ± (Bohr^-3/2). Same as the GaussView default |
| `grid_quality` | standard | Grid spacing. coarse 0.5 / standard 0.35 / fine 0.25 Bohr. Made coarser automatically for large molecules |

| File | Contents |
|---|---|
| `<output name>_mo<number>_<orbital>.cube` | Orbital values on the grid (Bohr^-3/2). For example `_mo5_homo.cube`, `_mo4_homom1.cube` (HOMO-1), `_mo7_lumop1.cube` (LUMO+1). Open shells get `_alpha` / `_beta` |
| `<output name>_mo_energies.csv` | Energies (Hartree and eV) and occupations of all orbitals |
| `<output name>_spe.xyz` | The computed structure. Energy and settings in the comment line |
| `<output name>_dft.csv` | DFT single point energy |
| `<output name>_log.txt` | Input settings, software versions, results, HOMO and LUMO energies and the gap |

## ColabDFT Fukui

[ColabDFT_Fukui_en.ipynb](ColabDFT_Fukui_en.ipynb) runs three DFT single points with N, N+1 and N−1 electrons on the input structure as it is, and computes Fukui functions (f⁺, f⁻, f⁰ and the dual descriptor Δf) from the differences of the electron densities. It shows a table of atomic values (differences of Hirshfeld populations) and a 3D isosurface of the chosen function. It also gives the Hirshfeld and CM5 charges of the N-electron state, the vertical ionization energy and electron affinity, and the chemical potential μ, hardness η and electrophilicity ω from them. DFT runs three times, so it takes about three times as long as the ESP notebook. f⁺ and the electron affinity come from an anion, so def2-TZVPD is more reliable. It does not optimize the structure, and needs neither an MLIP nor a token. The charge, multiplicity, functional and basis set items are the same as in [ColabDFT SPE](#colabdft-spe).

| Item | Default | Description |
|---|---|---|
| `cation_multiplicity`, `anion_multiplicity` | 0 | Multiplicity of the N−1 and N+1 states. 0 is automatic (2 for a closed shell, otherwise one lower than the N state) |
| `fukui_view` | f- | Function shown in 3D (f⁻, f⁺, f⁰, Δf). All four cube files go into the ZIP |
| `isovalue` | 0.005 | Isosurface value ± (e/Bohr³). Green is positive, purple negative |
| `grid_quality` | standard | Grid spacing. coarse 0.5 / standard 0.35 / fine 0.25 Bohr |

| File | Contents |
|---|---|
| `<output name>_fukui.csv` | Per atom: Hirshfeld charges (N, N+1, N−1), CM5 charge (N), f⁺, f⁻, f⁰, Δf |
| `<output name>_fukui_minus.cube`, `_fukui_plus.cube`, `_fukui_zero.cube`, `_dual_descriptor.cube` | f⁻, f⁺, f⁰ and Δf on the grid (e/Bohr³) |
| `<output name>_gv_cm5.log` etc. | Logs for the charge coloring of GaussView (Results → Charge Distribution): `_gv_hirshfeld`, `_gv_cm5`, `_gv_fukui_minus`, `_gv_fukui_plus`, `_gv_fukui_zero`, `_gv_dual_descriptor`. GaussView does not read the Hirshfeld and CM5 blocks, so each value is **in the Mulliken block** (GaussView calls it Mulliken, but it holds the quantity in the file name) |
| `<output name>_spe.xyz` | The computed structure. Energy of the N state and settings in the comment line |
| `<output name>_dft.csv` | DFT energies of the three states |
| `<output name>_log.txt` | Input settings, software versions, energies of the states, IP, EA, μ, η, ω, atoms with the largest Fukui values |

## ColabDFT UV

[ColabDFT_UV_en.ipynb](ColabDFT_UV_en.ipynb) runs a DFT single point on the input structure as it is, then computes excited states by **TD-DFT (or TDA)**, and shows a table of excitation energies, oscillator strengths and main transitions, and the UV-vis absorption spectrum. It does not optimize the structure, and needs neither an MLIP nor a token. The charge, multiplicity, basis set and solvent items are the same as in [ColabDFT SPE](#colabdft-spe); CAM-B3LYP (long-range corrected, better for charge-transfer excitations) is also offered as a functional.

| Item | Default | Description |
|---|---|---|
| `input_mode` | file | "file" picks an xyz or gjf. "draw" opens the structure editor (JSME), as in [ColabDFT ESP](#colabdft-esp) |
| `td_method` | TDDFT | TDDFT (full linear response, as Gaussian's TD) or TDA (Tamm–Dancoff approximation; more stable, a little faster) |
| `n_states` | 20 | Number of excited states (1–100). More states reach shorter wavelengths |
| `peak_width` | 0.4 | Peak width σ of the spectrum (eV, half width at 1/e), GaussView's default |
| `wavelength_min` / `wavelength_max` | 200 / 800 | Wavelength range of the plot (nm) |

The spectrum is the sum of Gaussian functions weighted by the oscillator strengths (the same formula as GaussView; ε in L mol⁻¹ cm⁻¹). Closed shells use RKS and only singlet excitations; open shells use UKS. With a solvent, the excitations use non-equilibrium solvation (the optical dielectric constant). The VV10 part of ωB97M-V is not included in the excitations.

| File | Contents |
|---|---|
| `<output name>_uv_states.csv` | Energy (eV), wavelength (nm), oscillator strength, convergence and main transitions of each excited state |
| `<output name>_uv_spectrum.csv` | The plotted spectrum (wavelength and ε) |
| `<output name>_uv.log` | Excited states in the format of Gaussian's TD output. GaussView shows the spectrum under Results → UV-VIS (not the result of a Gaussian calculation) |
| `<output name>_spe.xyz` | The computed structure. Ground-state energy and settings in the comment line |
| `<output name>_dft.csv` | Ground-state DFT energy |
| `<output name>_log.txt` | Input settings, software versions, all excited states |

## Solvent (SMD, PCM)

In the notebooks that use DFT, `dft_solvent` (solvent) and `dft_solvent_model` (solvent model) in the form add an implicit solvent (GPU4PySCF). The default is the gas phase.

- **SMD** (default): includes the full solvation free energy (electrostatics plus cavity, dispersion and related terms), so it suits solvation energies and reaction and activation energies in solution
- **IEF-PCM / C-PCM**: electrostatics only. The dielectric constant comes from the same database as SMD (Minnesota Solvent Descriptor Database)
- The structures stay as they are (the MLIP works in the gas phase). They are not reoptimized in the solvent
- A solvent adds some memory and time, depending on the number of surface points
- Solvents work only with gpu4pyscf on a GPU

## Thermochemistry (ZPE, H, S, G)

With a vibrational analysis, thermochemical corrections are computed from the MLIP frequencies (`run_vibrations` in ColabMLIP Opt and Workflow, and the transition state in TS and Workflow). Both the RRHO values (ideal gas, rigid rotor, harmonic oscillator, as in Gaussian's freq) and Grimme's **quasi-RRHO** values, which move the entropy of low modes (below about 100 cm⁻¹) toward that of a free rotor, are given. For molecules with many low modes, such as a catalyst with a substrate, quasi-RRHO gives more reliable ΔG, so ΔG‡ and the like use quasi-RRHO.

- With DFT on, **G = E(DFT) + G correction (MLIP, quasi-RRHO)** and ΔG and ΔG‡ are shown too (the usual "high-level single point + low-level thermal correction" scheme)
- The Thermochemistry block of `_freq.log` has the RRHO values in Gaussian's format (the quasi-RRHO values are in `log.txt`)
- The standard state is 1 atm (Gaussian's default) or 1 mol/L. With 1 mol/L, the G of every molecule rises by RT ln(24.46) ≈ 1.89 kcal/mol (298 K); the ΔG of reactions that keep the number of molecules does not change
- Imaginary frequencies with |ν| ≥ 20 cm⁻¹ (such as the reaction coordinate of a TS) are left out. Smaller ones are treated as numerical noise and counted as real frequencies of the same size
- The symmetry number is taken as 1 (for a symmetric molecule, G is lower by RT ln σ). The translational mass uses average atomic masses

## DFT memory and time

In the MLIP notebooks (ColabMLIP Opt, TS and Workflow), if the DFT single points fail, **only DFT is skipped and the notebook goes on to save the MLIP results**. The reason is shown as a note and written to `log.txt`. Energies of the structures that finished before the failure are kept in `dft.csv`.

DFT is skipped when:

- **Memory is expected to run out.** Before starting, the notebook estimates the size of the three-center integrals for density fitting. gpu4pyscf keeps them in GPU memory, or in CPU memory if they do not fit. If CPU memory also runs out, Colab does not raise an error: the runtime crashes and the MLIP results are lost too. When that looks likely, DFT is skipped without starting
- **Memory runs out during the calculation** (for example a GPU out-of-memory error)
- **The time limit is exceeded.** When the DFT time limit (default 60 min, total over all structures) has passed, the calculation stops, even in the middle of an SCF. If the next structure would take as long as the previous one and cannot finish in time, it is not started
- **The Colab runtime is about to end.** A free Colab runtime lasts at most about 12 hours. DFT that would not finish 15 minutes before 12 hours from the start of the runtime is stopped (even with the limit set to 0)
- Any other error occurs in the DFT calculation

**Memory warnings:** when memory looks tight, a note is shown in the structure preparation cell (before the MLIP calculations start) and in the DFT cell. The size of the three-center integrals is an upper bound; it is often smaller in practice because small integrals are screened out. As a guide, on a T4 (15 GB GPU, about 12 GB CPU memory), for a molecule of about 80 atoms, def2-SVP fits in GPU memory, while def2-TZVP and larger are expected to exceed CPU memory too, so DFT is skipped.

ColabDFT SPE, ESP, MO, Fukui and UV exist to run DFT, so they do not skip it. They only show a note when memory looks tight.

About Colab timeouts:

- A free runtime lasts at most about 12 hours (longer with Colab Pro)
- If you don't interact with the browser for a long time, the runtime can disconnect even while a calculation runs. Keep the tab open during long calculations
- When the runtime ends, all results on the Colab machine are lost. Download the ZIP after each run

## Code layout

Notebook cells only take the form values and call functions. The calculations live in the [`colabuma/`](colabuma) package of this repository. In "2. File selection and checks", each notebook fetches this repository into Colab (`git clone`) and imports it. Adding a notebook does not duplicate the shared code, and a fix goes in one place.

| Module | Contents |
|---|---|
| `env.py` | GPU and token checks, install, Hugging Face login, model load (once per session) |
| `structure.py`, `draw.html` | Upload, drawing input (JSME → 3D with RDKit), reading xyz and gjf, charge and multiplicity checks, 3D view |
| `opt.py` | Optimization and progress bars, vibrational analysis (numerical Hessian), results of the Opt notebook |
| `scan.py` | Relaxed scan |
| `conf.py` | Conformer search (bonding check, high-temperature MD, duplicate check) |
| `ts.py` | DMF, Sella, TS checks, simple IRC check |
| `dft.py` | DFT single points (gpu4pyscf, or CPU PySCF if the GPU is unavailable), memory estimate, time limit |
| `esp.py` | Electron density and ESP on a grid, cube output, isosurface view |
| `mo.py`, `mo_explorer.html` | Molecular orbitals on a grid, orbital energies, clickable level diagram with positive and negative isosurfaces |
| `fukui.py` | DFT with N and N±1 electrons, Hirshfeld analysis, CM5 charges, Fukui functions and conceptual DFT indices |
| `uv.py` | TD-DFT (TDA) excited states, main transitions, UV-vis spectrum |
| `thermo.py` | Thermochemical corrections from frequencies (RRHO, quasi-RRHO) |
| `gaussian.py` | Writing Gaussian logs (opt / scan / freq / path) and gjf files |
| `output.py` | log.txt and the ZIP |

To try code from another branch, set `COLABUMA_REF` in cell "2." to that branch name (restart the session if the code was already fetched). If you clone the repository locally and open a notebook from it, the `colabuma` in that folder is used.

The notebooks normally use the latest code on main. To reproduce the version used in a paper, set `COLABUMA_REF` to a release tag (for example `v0.3.0`). The version and commit used are written under "[Software]" in `log.txt`.

The Japanese and English versions of a notebook share the same code cells and differ only in the first (explanation) cell. When changing a code cell, change it in both files.

## Notes

- An optimization can converge to a saddle point. Check important structures with a vibrational analysis.
- A machine learning potential (MLIP) does not replace DFT. Confirm final energy comparisons with DFT.
- For small molecules (up to a few tens of atoms), using DFT directly is often more reliable.
- Supported elements are H–Bi (atomic numbers 1–83).
- `_opt.log` imitates Gaussian's format for viewing; it is not a Gaussian result. Energies (Hartree) and forces are MLIP values. The threshold column holds the form's fmax converted to Hartree/Bohr, with the same ratios as Gaussian's defaults.
- The vibrational analysis builds the Hessian from central differences of MLIP forces (0.01 Å), projects out translations and rotations, and diagonalizes. Imaginary frequencies with an absolute value under 20 cm⁻¹ are treated as numerical noise and not counted (`freq.txt` also lists the values before projection).

## Acknowledgments

ColabChem draws heavily on [ColabReaction](https://github.com/BILAB/ColabReaction) (Bioinformation Engineering Laboratory, The University of Tokyo; [ColabReaction.net](https://colabreaction.net/)). The idea of searching for transition states on Google Colab with a machine learning potential (UMA) and Direct MaxFlux (DMF), and much of the notebook design, follow ColabReaction.

- M. Karasawa, C. S. Leow, H. Yajima, S. Arai, H. Nishizaki, T. Terada, H. Sato, "ColabReaction: Accelerating Transition State Searches with Machine Learning Potentials on Google Colaboratory", *J. Chem. Inf. Model.* **65**, 11908–11914 (2025). https://doi.org/10.1021/acs.jcim.5c02398

## Citation

If you use ColabChem in a publication, please cite ColabChem together with the methods you used. The citation information for ColabChem is in [CITATION.cff](CITATION.cff); you can copy it in APA or BibTeX format from "Cite this repository" on the right side of the GitHub repository page.

- R. Chiba, ColabChem, Zenodo, https://doi.org/10.5281/zenodo.24035698 (this DOI covers all versions; each version has its own DOI on the Zenodo page, v0.6.0 is 10.5281/zenodo.25110383, v0.5.0 is 10.5281/zenodo.24964523, v0.4.0 is 10.5281/zenodo.24960926 and v0.3.0 is 10.5281/zenodo.24035699)
- A. H. Larsen *et al.*, *J. Phys.: Condens. Matter* **29**, 273002 (2017). (ASE, used by all notebooks)

For the notebooks that use an MLIP (ColabMLIP), also cite (not needed for ColabDFT, which does not use one):

- B. M. Wood *et al.*, "UMA: A Family of Universal Models for Atoms", arXiv:2506.23971 (2025) (when UMA is used).
- D. S. Levine *et al.*, "The Open Molecules 2025 (OMol25) Dataset, Evaluations, and Models", arXiv:2505.08762 (2025).
- fairchem: https://github.com/facebookresearch/fairchem
- X. Fu *et al.*, "Learning Smooth and Expressive Interatomic Potentials for Physical Property Prediction", arXiv:2502.12147 (2025) (when eSEN is used).
- E. Qu *et al.*, "A recipe for scalable attention-based ML potentials: unlocking long-range accuracy with all-to-all node attention", arXiv:2603.06567 (2026) (when AllScAIP is used).

If you used the transition state search of ColabMLIP TS, also cite:

- S.-i. Koda and S. Saito, *J. Open Source Softw.* **11**, 10379 (2026). (PyDMF)
- S.-i. Koda and S. Saito, *J. Chem. Theory Comput.* **20**, 2798–2811 (2024). (Direct MaxFlux)
- S.-i. Koda and S. Saito, *J. Chem. Theory Comput.* **20**, 7176–7187 (2024); **21**, 3513–3522 (2025). (FB-ENM, CFB-ENM)
- E. D. Hermes, K. Sargsyan, H. N. Najm, J. Zádor, *J. Chem. Theory Comput.* **18**, 6974–6988 (2022). (Sella)

If you used DFT single points (ColabMLIP Opt, TS, Workflow, ColabDFT), also cite:

- PySCF (Q. Sun *et al.*, *J. Chem. Phys.* **153**, 024109 (2020))
- GPU4PySCF (X. Wu *et al.*, arXiv:2404.09452 (2024))

If you used a solvent, also cite the model you used:

- A. V. Marenich, C. J. Cramer, D. G. Truhlar, *J. Phys. Chem. B* **113**, 6378–6396 (2009). (SMD)
- E. Cancès, B. Mennucci, J. Tomasi, *J. Chem. Phys.* **107**, 3032–3041 (1997). (IEF-PCM)
- V. Barone, M. Cossi, *J. Phys. Chem. A* **102**, 1995–2001 (1998). (C-PCM)

If you used the thermochemistry (quasi-RRHO), also cite:

- S. Grimme, *Chem. Eur. J.* **18**, 9955–9964 (2012).

If you used ColabDFT UV, also cite:

- M. E. Casida, in *Recent Advances in Density Functional Methods, Part I*, D. P. Chong (ed.), World Scientific, 155–192 (1995). (linear-response TD-DFT)
- S. Hirata, M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291–299 (1999). (TDA, if used)
- T. Yanai, D. P. Tew, N. C. Handy, *Chem. Phys. Lett.* **393**, 51–57 (2004). (CAM-B3LYP, if used)

If you used ColabDFT Fukui, also cite:

- R. G. Parr, W. Yang, *J. Am. Chem. Soc.* **106**, 4049–4050 (1984). (Fukui functions)
- W. Yang, W. J. Mortier, *J. Am. Chem. Soc.* **108**, 5708–5711 (1986). (condensed Fukui functions)
- C. Morell, A. Grand, A. Toro-Labbé, *J. Phys. Chem. A* **109**, 205–212 (2005). (dual descriptor, if you used Δf)
- F. L. Hirshfeld, *Theor. Chim. Acta* **44**, 129–138 (1977). (Hirshfeld charges)
- A. V. Marenich, S. V. Jerome, C. J. Cramer, D. G. Truhlar, *J. Chem. Theory Comput.* **8**, 527–541 (2012). (CM5 charges)

ColabChem was developed with AI coding assistance (Claude Code).

## License

- Notebooks and shared code (`colabuma/`): [MIT License](LICENSE)
- UMA, eSEN and AllScAIP model weights: under the FAIR Chemistry License v1 ([facebook/UMA](https://huggingface.co/facebook/UMA), [facebook/OMol25](https://huggingface.co/facebook/OMol25)). The weights are not included in this repository; each user downloads them from Hugging Face after accepting the license

### Software installed at runtime

This repository does not include the software below. When a notebook runs, it is installed into the Colab session from PyPI or Ubuntu packages (apt), and used under its own license.

| Software | Notebooks | License |
|---|---|---|
| [fairchem-core](https://github.com/facebookresearch/fairchem) | All but ColabDFT | MIT |
| [ASE](https://gitlab.com/ase/ase) | All | LGPL-2.1-or-later |
| [py3Dmol](https://github.com/3dmol/3Dmol.js) | All | MIT |
| [PyDMF](https://github.com/shin1koda/dmf) (`pydmf`) | TS, Workflow | MIT |
| [Sella](https://github.com/zadorlab/sella) | TS, Workflow | LGPL-3.0 |
| [cyipopt](https://github.com/mechmotum/cyipopt) | TS, Workflow | EPL-2.0 |
| [Ipopt](https://github.com/coin-or/Ipopt) (apt `coinor-libipopt-dev`, 3.11 series) | TS, Workflow | CPL-1.0 (EPL-2.0 from 3.13) |
| MUMPS (linear solver used by Ipopt, installed with it by apt) | TS, Workflow | CeCILL-C |
| [GPU4PySCF](https://github.com/pyscf/gpu4pyscf) (`gpu4pyscf-cuda12x`, `gpu4pyscf-libxc-cuda12x`) | Opt, TS, Workflow (DFT), ColabDFT | Apache-2.0 |
| [CuPy](https://cupy.dev/) (`cupy-cuda12x`) | Opt, TS, Workflow (DFT), ColabDFT | MIT |
| [cuTENSOR](https://developer.nvidia.com/cutensor) (`cutensor-cu12`) | Opt, TS, Workflow (DFT), ColabDFT | NVIDIA proprietary license |
| [PySCF](https://github.com/pyscf/pyscf) | Opt, TS, Workflow (DFT), ColabDFT | Apache-2.0 |
| [pyscf-dispersion](https://github.com/pyscf/dispersion) | Opt, TS, Workflow (DFT), ColabDFT | Apache-2.0 |
| [RDKit](https://github.com/rdkit/rdkit) | ColabDFT ESP, MO, Fukui and UV (only with the draw input) | BSD-3-Clause |
| [JSME](https://jsme-editor.github.io/) (structure editor; not installed, the browser loads it from jsDelivr when shown) | ColabDFT ESP, MO, Fukui and UV (only with the draw input) | BSD-3-Clause |

These licenses are as stated by each package's distribution (PyPI and Ubuntu packages) as of November 2026. Libraries they depend on (PyTorch, NumPy, SciPy, etc.) are installed as well. Check each distribution for the exact terms.
