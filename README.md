# The Bullet Cluster without dark matter? Lensing and collision velocity in hyperconical gravity

Code and data behind *The Bullet Cluster without dark matter? Lensing and collision velocity in hyperconical gravity* (R. Monjo and R. Ullah). The Bullet Cluster is tested against hyperconical modified gravity (HMG) through two observables at once: the strong-lensing deflections around its three core regions, and the collision velocity that a constrained reconstruction of the merger requires at a separation of 2.5 Mpc. The acceleration scale is fixed by the lensing and then held fixed, so the velocity is a prediction and not a second fit. MOND and a cold dark matter halo are put through the same treatment for comparison.

Every observational value, model parameter and numerical setting is declared in [`parameters.json`](parameters.json) with its unit and the reference it comes from. Nothing else is written into the code except universal constants and unit conversions.

## Running it

```bash
pip install -r requirements.txt
python verify_results.py
python scripts/verify_manuscript.py
```

The first runs the steps in dependency order into `outputs/` and checks every file against its counterpart in `tables/`, which is what the paper quotes. The second holds a curated list of the numbers written in the prose of `main.tex`, each paired with the field of the output file that produces it, and checks that the two agree and that the literal string is present in the text. Both return a non-zero status on failure. `python verify_results.py --list` prints the order without running anything, and `verify_manuscript.py --list` the claims with their sources. Individual steps run from inside `scripts/`:

```bash
cd scripts
python run_mond_reproduction.py
python run_pair_abundance.py --pairs ../data/raw/mice_bullet_like_pairs.csv \
       --out-prefix ../outputs/pair_abundance
```

Several steps depend on earlier ones: `run_a0eff.py`, `run_clean_apertures.py` and `run_predict_s.py` need the Plummer fits, `run_collision_velocity.py` and `run_predict_s.py` read `a0eff.csv`, `run_collision_velocity.py` also reads `baryon_reference.csv`, `timing_calibration_bins.csv` and the `tau_extrapolation.csv` of `run_tau_floor.py`, which reads the pairs and bins of the three calibration runs, `run_vicinity_sensitivity.py` and `run_orbit_sensitivity.py` read `collision_velocity.csv`, `run_numerics_convergence.py` exercises the field at the vicinity parameters in `predict_s.csv`, `run_carry_field.py` reads both `a0eff.csv` and the pair table that `run_pair_abundance.py` writes, `run_phantom_3d.py` and `make_figures.py` read `three_way_comparison.csv`, `run_phantom_3d.py` also reads `a0eff.csv`, and `make_figures.py` also needs the phantom-density grid. `verify_results.py` runs them in an order that satisfies all of it.

## What each script does

| Script | Result |
|---|---|
| `mond_lensing.py` | Milgromian field, deflection integral, Plummer solver, error propagation |
| `hmg_lensing.py` | the HMG field of a Plummer sphere, with the projective factor and the vicinity |
| `parameters.py` | reads `parameters.json`; run it to print every input with its unit and reference |
| `run_mond_reproduction.py` | reproduces the published Milgromian lensing masses from the general-relativistic ones |
| `run_numerics_convergence.py` | accuracy of the deflection integral at the node count used |
| `hmg_deflection_derivation.py` | symbolic reduction of the perturbed hyperconical metric to its deflection law |
| `run_hmg_w.py` | measures how strongly light responds to the excess of the HMG field over the Newtonian part |
| `prediction_lensing_vs_dynamics.py` | the space-like part of the HMG acceleration, the effective acceleration g<sub>dyn</sub> and the full projective gradient, against the KiDS-1000 isolated-galaxy signal |
| `run_three_way.py` | lensing masses required by general relativity, MOND and HMG, per core and aperture |
| `run_phantom_3d.py` | total MOND density of the three cores at their measured separations, on a 320<sup>3</sup> grid, its projection in Fig. 1, and the change that the other cores produce in each aperture under the three budgets |
| `run_a0eff.py` | the effective acceleration scale each core and baryonic budget requires, with the 80 and 100 kpc apertures and with all four |
| `run_clean_apertures.py` | the same measurement restricted to apertures whose annuli do not overlap |
| `run_predict_s.py` | the vicinity amplitude predicted from the baryonic density, and the vicinity radius the measured scale implies |
| `run_baryon_reference.py` | the baryons measured around the three cores, counted once: the published apertures overlap |
| `timing_orbit.py` | the orbit of the timing argument, integrated from the Hubble flow along the expanding background, and the free-fall crossing time used to sort pairs |
| `run_collision_velocity.py` | baryonic mass each theory needs to reach the observed speed, the same at the speed ratios the calibration leaves open and for other treatments of the subclump, and the impact-parameter correction |
| `run_vicinity_sensitivity.py` | what holding the acceleration scale fixed along the orbit costs, against the scale left radial |
| `run_orbit_sensitivity.py` | the same orbits started at other redshifts, ended at the pericentre, and with masses that grow along the orbit, on the halo pairs and at the Bullet |
| `run_pair_abundance.py` | how often a cold dark matter halo catalogue assembles a pair closing as fast as the Bullet |
| `run_carry_field.py` | the same pairs extrapolated under the Milgromian and hyperconical fields, which shows that the Newtonian extrapolation is the consistent one |
| `run_timing_calibration.py` | calibrates the timing argument against the halo catalogue: measured against predicted approach speed, binned in the free-fall crossing time over the age of the universe; `--sample wide` repeats it over the wider query, and `--sample outside` over the pairs of the wider query that are not in the sub-volume |
| `run_tau_floor.py` | the same time-scale for the Bullet, the lower limit halo exclusion puts on it, and where a straight line through the lower half of each calibration sample would put the ratio at the Bullet |
| `make_figures.py` | Fig. 1 of the paper, the total surface density of the three cores in MOND |
| `verify_manuscript.py` | every number quoted in the prose of `main.tex`, against the output field that produces it |

## Data

`data/raw/baryonic_budget_zhang2026.csv`, `data/raw/gr_lensing_masses_cha2025.csv` and `data/raw/mond_lensing_masses_zhang2026.csv` are Tables I to IV of Zhang et al. (2026), Phys. Rev. D 114, 023001, arXiv:2606.19454, with the general-relativistic masses at 250 kpc from Cha et al. (2025), ApJ 987, L15. Masses are in units of 10<sup>14</sup> M<sub>☉</sub> and radii in kpc. Each file carries its provenance in its header.

`data/raw/kids_isolated_brouwer2021.csv` is the isolated-galaxy weak-lensing measurement of Brouwer et al. (2021), A&A 650, A113, in four stellar-mass bins, with the baryonic mass of each bin.

`data/raw/mice_bullet_like_pairs.csv` holds the Bullet-like halo pairs drawn from the MICE Grand Challenge lightcone of Fosalba et al. (2015), MNRAS 448, 2987, and Crocce et al. (2015), MNRAS 453, 1513, over the whole halo catalogue, z = 0.07 to 1.40: their masses, proper separation, mean redshift, halo exclusion limit and approach speed. Extrapolated speeds are not stored, because `run_pair_abundance.py` computes them. That script also runs on the halo catalogue itself through `--catalogue`, a `.parquet` or `.csv` of friends-of-friends haloes as distributed by CosmoHub, which reselects the pairs from scratch and, with `--save-selection`, rewrites this file; the parquet path needs `pyarrow`.

`data/raw/mice_timing_pairs.csv` holds the 632 approaching halo pairs, above the exclusion limit, selected from the MICE lightcone between z = 0.35 and z = 0.55 for the calibration of the timing argument: masses, proper separation, mean redshift, exclusion limit and measured approach speed. `run_timing_calibration.py` reads it by default and rebuilds the selection from a halo catalogue with `--catalogue`. `data/raw/mice_timing_pairs_wide.csv` holds the 2025 pairs of the wider query of Table 1, z = 0.2 to 1.0, selected with the same cuts; `--sample wide` reads it. It contains the 632 pairs of the sub-volume, and `--sample outside` leaves them out. The catalogues themselves are not here: MICE distributes them through CosmoHub, where they are obtained by registration. One query of the MICECAT v2.0 catalogue serves all three selections, since each script keeps the redshift range and masses it needs:

```sql
SELECT unique_halo_id, lmhalo, xhalo, yhalo, zhalo, vxhalo, vyhalo, vzhalo, z_cgal
FROM micecatv2_0_view
WHERE flag_central = 0 AND lmhalo > 14.0
```

```
python scripts/run_timing_calibration.py --catalogue CATALOGUE.parquet --save-selection
python scripts/run_timing_calibration.py --sample wide --catalogue CATALOGUE.parquet --save-selection
python scripts/run_pair_abundance.py --catalogue CATALOGUE.parquet --save-selection
```

The systematic quoted in the paper is the 16 to 84 per cent range of the lowest bin of the sub-volume; the pairs of the wider query outside the sub-volume, which cover the redshift of the Bullet, check that spread.

## Outputs

`tables/` holds the result of every step as the paper quotes it, and `figures/` the figure it prints. `make_figures.py` rewrites `figures/`; everything else writes to `outputs/`, which is not tracked.

## Manuscript

`main.tex` is the source of the paper. Its bibliography is `refs.bib`, and `aa.bst` is the Astronomy and Astrophysics
style it is set in, so `pdflatex main`, `bibtex main`, `pdflatex main` twice rebuilds the document. The figure it
prints is `figures/fig1_convergence.pdf`.

## Licence

The MIT licence below covers the code and the tables derived here. `aa.bst` is the bibliography style of Astronomy and Astrophysics, distributed by EDP Sciences for authors of the journal, and carries its own terms. The files under `data/raw/` whose names begin with `mice_` are selections and summaries derived from the MICE Grand Challenge simulation, which is distributed through CosmoHub; no catalogue is redistributed here. Work using them should carry the CosmoHub acknowledgement and cite Tallada et al. (2020) and Carretero et al. (2017), as the paper does.

MIT, see [`LICENSE`](LICENSE).
