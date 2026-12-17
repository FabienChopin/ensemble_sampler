# ES-MDA around a black-box simulation code: decisions and open threads

Living document: updated as the design evolves. Status legend:

- ✅ **decided**: agreed on, to be implemented as stated
- ❓ **open**: question waiting for an answer
- 🕓 **later**: idea mentioned, deliberately postponed
- ❌ **rejected**: considered and dropped, with the reason

```mermaid
flowchart LR
    ROOT(["ES-MDA<br/>black-box code"])

    ROOT --> WF["Workflow"]
    ROOT --> PAR["Parameters / prior"]
    ROOT --> DAT["Data / errors"]
    ROOT --> ALG["Algorithm"]
    ROOT --> UX["User experience"]
    ROOT --> VAL["Validation / repo"]

    WF --> WF1["✅ esmda check + esmda run<br/>(loops all iterations)"]
    WF --> WF10["✅ Launch commands in a separate<br/>calcul.yaml (set up once);<br/>esmda runs on the front-end node"]
    WF --> WF14["✅ Shared scratchdir:<br/>no file transfer"]
    WF --> WF11["✅ Resume after interruption;<br/>refused if config changed"]
    WF --> WF12["✅ Posterior always simulated<br/>(Na + 1 ensembles)"]
    WF --> WF13["❌ No cluster script in the repo:<br/>written by the developer on a closed cluster"]
    WF --> WF2["✅ 1 job per ensemble,<br/>launched by the command"]
    WF --> WF3["✅ .npy files,<br/>keep every iteration"]
    WF --> WF4["✅ Python on cluster;<br/>no failed runs"]
    WF --> WF15["🕓 Long process on front-end:<br/>tmux / nohup, centre rules"]
    WF --> WF16["✅ Example runs the vectorised simulator;<br/>per-member pipeline (thermo1d) as template"]
    WF --> WF5["❓ X → code input<br/>(user's transformation)"]
    WF --> WF17["✅ netCDF3 codes: CDL base case,<br/>prior variables replaced by name"]
    WF --> WF18["✅ CDL example: exemple_cdl/,<br/>CDL + source_term.txt, declared columns"]
    WF --> WF6["✅ parametres.npz / sorties.npz:<br/>arrays named after the YAML,<br/>no layout file"]
    WF --> WF9["✅ One folder per iteration"]
    WF --> WF7["❌ Positions in the YAML<br/>(see D12)"]
    WF --> WF8["✅ Code outputs on the code's<br/>own abscissa (given in sorties.npz)"]

    PAR --> P1["✅ Any number of curves,<br/>free names, YAML order"]
    PAR --> P2["✅ Each curve on a declared<br/>abscissa (abscisses: debut, fin, points)"]
    PAR --> P3["✅ 3 prior styles: between A and B,<br/>ref ± x %, ref ± x (units)"]
    PAR --> P4["✅ Constant uncertainty,<br/>1 correlation length/param"]
    PAR --> P5["✅ Parameters independent"]
    PAR --> P6["✅ Positivity when wanted:<br/>loi lognormale"]
    PAR --> P15["✅ normale / lognormale: ±1.96σ = band;<br/>uniforme: band = bounds"]
    PAR --> P17["✅ Kernel per parameter, required:<br/>gaussien / matern52 / matern32 / exponentiel"]
    PAR --> P18["✅ All eigenvalues kept,<br/>only negative ones set to 0"]
    PAR --> P16["🕓 Gaussian anamorphosis<br/>(any marginal)"]
    PAR --> P7["✅ Band = 95 % of values"]
    PAR --> P13["✅ Correlation length:<br/>always given, no default"]
    PAR --> P8["✅ Abscissa: user gives<br/>debut, fin, n points"]
    PAR --> P9["🕓 Varying correlation length"]
    PAR --> P10["🕓 Varying uncertainty"]
    PAR --> P11["🕓 Monotonicity"]
    PAR --> P12["✅ Distributions: normale, lognormale, uniforme<br/>(Gaussian anamorphosis, scipy.stats)"]
    PAR --> P19["✅ Scalars + curves on any<br/>named abscissa grid"]
    PAR --> P20["❌ Truncated normal<br/>(developer: too opaque)"]
    PAR --> P21["🕓 2D fields"]
    PAR --> P22["🕓 Study how PyMC<br/>declares priors (elegance)"]
    PAR --> P23["🕓 Full analysis: does a truncated<br/>normal break ES-MDA assumptions?"]
    PAR --> P24["✅ normale: band also as<br/>moyenne / ecart_type"]
    PAR --> P25["🕓 lognormale from mean / std<br/>(maybe one day)"]
    PAR --> P26["✅ Fixed parameters: « valeur »<br/>(number, list or file)"]
    PAR --> P27["🕓 Inverting an array<br/>without abscissa"]

    DAT --> D1["✅ 1 to ~10 series, any unit,<br/>own abscissas each"]
    DAT --> D2["✅ Diagonal R_ε,<br/>1 σ per series"]
    DAT --> D3["✅ Tool interpolates,<br/>truncates, stacks d"]
    DAT --> D4["✅ No output grid in the YAML:<br/>the code gives its abscissa"]
    DAT --> D5["✅ Interpolate the simulation<br/>onto measurement times"]
    DAT --> D6["🕓 Dense sampling ⇒<br/>over-confidence"]
    DAT --> D7["🕓 Model error"]
    DAT --> D8["✅ Measurement file: 2 columns<br/>(abscissa, value)"]
    DAT --> D14["✅ sigma: derniere_colonne<br/>(one sigma per measurement)"]
    DAT --> D15["🕓 Relative sigma<br/>(pourcent, minimum)"]
    DAT --> D9["🕓 Optional time window<br/>per series"]
    DAT --> D12["❌ Sensor positions in the YAML<br/>(only the user's code needs them)"]
    DAT --> D10["✅ Outputs on a declared abscissa<br/>(time or any other), same rule"]
    DAT --> D11["✅ sorties.npz: « nom » (Ne, n)<br/>+ « nom.abscisse » (n,)"]
    DAT --> D13["✅ Scalar measurement: « valeur »,<br/>output (Ne,) without abscissa"]

    ALG --> A1["✅ Constant α = number of<br/>iterations (user gives Na)"]
    ALG --> A2["✅ Ne user-chosen (1000–2000)"]
    ALG --> A3["✅ Solve the smaller system:<br/>Nd × Nd if Nd < Ne, else Ne × Ne"]
    ALG --> A4["✅ No localization"]
    ALG --> A5["🕓 Monitor spread collapse"]
    ALG --> A6["🕓 TSVD truncation"]
    ALG --> A7["🕓 Adaptive / decreasing α"]
    ALG --> A8["🕓 Localization if needed"]
    ALG --> A9["🕓 Literature review: what ES-MDA<br/>covers, its limits, variants"]

    UX --> U1["✅ Single commented YAML,<br/>French keys (abscisses, parametres, sorties)"]
    UX --> U5["✅ YAML sections sorties<br/>and esmda, all keys required"]
    UX --> U2["✅ esmda check:<br/>plot prior samples"]
    UX --> U3["✅ Messages in French"]
    UX --> U4["❓ Diagnostics per iteration"]
    UX --> U6["✅ esmda results:<br/>prior vs posterior, optional truth"]
    UX --> U11["🕓 CODEC: how much each scalar is<br/>determined by all the others"]
    UX --> U12["✅ Visual demo: why several<br/>iterations beat one"]
    UX --> U13["🕓 Simple cases where ES-MDA fails,<br/>for non-statisticians"]
    UX --> U10["✅ Scalars: mean ± std, band,<br/>Chatterjee ξ; no « largeur »"]
    UX --> U7["🕓 Web interface to define<br/>and try out priors"]
    UX --> U8["❌ Warn if posterior misfit<br/>> 2 sigma (removed)"]
    UX --> U9["❌ $CONFIG for the commands<br/>(one folder per variant)"]

    VAL --> V1["✅ Core test: exact update formula<br/>(statistical reference case removed)"]
    VAL --> V7["✅ Minimal dependencies:<br/>numpy, scipy, pyyaml; matplotlib optional"]
    VAL --> V8["✅ End-to-end non-regression:<br/>example vs tests/reference/exemple.npz"]
    VAL --> V6["✅ Ne-space update = original<br/>formula (tests pass)"]
    VAL --> V2["✅ Package esmda/ on main,<br/>README for new users"]
    VAL --> V3["🕓 Metrics: moments,<br/>energy distance"]
    VAL --> V4["🕓 Sweep Ne / Na / seeds"]
    VAL --> V5["🕓 Other ensemble samplers"]
    VAL --> V9["🕓 Diagnostics: are we outside<br/>what ES-MDA can do?"]
    VAL --> V10["✅ Code style: ruff, PEP 8/257, Google;<br/>code in English, interface in French"]

    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    classDef open fill:#f8d7da,stroke:#c62828,color:#000
    classDef later fill:#fff3cd,stroke:#b08900,color:#000
    class WF17,WF16,WF10,WF11,WF12,WF14,P15,P17,P18,U5,D8,WF6,WF8,WF9,WF1,WF2,WF3,WF4,P1,P2,P3,P4,P5,P6,P7,P8,P13,D1,D2,D3,D4,D5,A1,A2,A3,A4,U1,U2,U3,U6,V1,V2,V6,V7,V8,P12,P19,D10,D11,P24,D13,D14,U10,U12,V10,WF18,P26 done
    class WF5,U4 open
    class WF13,P20,D12,WF7,U9,U8 rejected
    classDef rejected fill:#e0e0e0,stroke:#757575,color:#000
    class P9,P10,P11,P16,P21,P22,P23,D9,WF15,D6,D7,A5,A6,A7,A8,V3,V4,V5,U7,P25,D15,U11,A9,U13,V9,P27 later
```

## Details

### Workflow
| | Item | Notes |
|---|---|---|
| ✅ | `esmda check` | Summary of parameters, data and run size, plus a figure of prior draws and measured data (`esmda_check.png` next to the YAML). |
| ✅ | `esmda run` instead of init/update | One command runs every iteration: writes `parametres.npz`, runs the launch commands, waits, reads `sorties.npz`, updates. Implemented in `esmda/workflow.py` (internal steps `init`, `compute`, `update`). |
| ✅ | Launch commands in `calcul.yaml`, not in the inversion YAML | Developer decision (2026-12-08): the command in the inversion YAML felt odd, and an end user should not have to know how the code is launched. `calcul.yaml` sits next to the inversion YAML (or `--calcul`), written once by whoever installs the code: a list of bash commands run in order per ensemble (e.g. `ccc_msub --wait …` then a concatenation script). Environment variables `$DOSSIER`, `$ITERATION`, `$MEMBRES`, `$ITERATIONS`, `$PARAMETRES`, `$POSITIONS`; `python3` = esmda's interpreter. Not part of the resume fingerprint: it can be fixed before resuming. |
| ❌ | `esmda > simulation` with `{dossier}` placeholders | Replaced by `calcul.yaml` (above). The old key is now just an unknown key. |
| ❌ | Separate `esmda init` / `esmda update` commands driven by a user shell script | Tried, then dropped (developer decision 2026-12-08): the loop belongs in `esmda run`; only the launch lines are the user's. |
| ✅ | Where `esmda run` runs | On the supercomputer's front-end node. Simulations run on compute nodes. Front-end and compute nodes share the scratchdir, where the work folder lives (`esmda > dossier` can be an absolute path there): no file transfer, the command only submits and waits (e.g. `sbatch --wait`). |
| 🕓 | Long-lived process on the front-end | Run inside tmux/screen or nohup; check the centre's rules on long processes. A killed process is not a problem: re-run `esmda run` to resume. |
| ✅ | Resume | Re-running `esmda run` resumes at the last finished step. No state file: iteration k is finished when `iteration_k/d.npy` exists (written last); the config fingerprint is in `empreinte.txt`. Atomic file writes; per-step random generator seeded by (seed, step), so a resumed run is bit-identical to an uninterrupted one (tested). An existing `sorties.npz` is not recomputed. |
| ✅ | Safety | Resume refused if the YAML (except comments), a reference file or a measurement file changed (SHA-256 fingerprint; parameter and series order included). Refuses a non-empty folder that is not an ES-MDA run. Clear errors on command failure, missing or invalid `sorties.npz` (named entries, shapes, coverage, NaN, truncation), missing or invalid `calcul.yaml` (`esmda check` warns about the latter without failing). |
| ❌ | Lock against two simultaneous `esmda run` | Removed (developer decision): a robust lock across front-end nodes on a parallel file system is not simple. Documented rule instead: one `esmda run` at a time per folder, not checked. |
| ✅ | Misfit printed at each iteration | Per series: mean over members of the RMS misfit in units of sigma (≈ 1 means fit within noise). |
| ✅ | Posterior always simulated | After the last update, one more ensemble run on the posterior; final misfit printed; `sorties.npz` and `d.npy` saved in `iteration_Na/`. Resumable like the other steps. |
| ❌ | Cluster submission script | Removed. The cluster is closed: the developer writes the submission script there, and real results never come back here. The repo ships only what runs locally: the toy Python simulator, plugged in by `exemple/calcul.yaml`. The tool's side is the file contract (`parametres.npz` out, `sorties.npz` back, commands return when done). |
| ✅ | Toy simulator | `exemple/simulateur_jouet.py` stands in for the developer's code and is the model adapter: 1D heat conduction in a 10 mm wall, imposed surface temperature, adiabatic back face, implicit scheme vectorized over members (~2 s per ensemble of 1000). Reads `parametres.npz` by name: `temperature_surface` (curve of time, else a ramp), `conductivite*` (one layer each), `capacite_thermique` (scalar, else 2e6). Holds its own sensor positions and time grid, writes `sorties.npz`. |
| ✅ | Example runs the vectorised simulator; per-member pipeline kept as a template (2026-12-15, replaces « Example runs like a real code », 2026-12-10) | 2026-12-15: `exemple/calcul.yaml` runs `simulateur_jouet.py` again (all members in one call, ~10 s). Developer: « I really don't want anyone to discover this repo with this shitty example »: with the per-member pipeline, `esmda run exemple/config.yaml` took ~40 min on one core (5000 runs × ~0.5 s). The per-member pipeline below stays as the template for a real code: its commands are commented at the end of `calcul.yaml` and described in the guide; tests set them explicitly and still check they are bit-identical to the simulator. Results unchanged. Earlier (2026-12-10): Developer: « replicate the behaviour of the code that I have, not from physical perspective but from pipeline perspective ». `exemple/code_jouet/thermo1d` is a fake code: one member per call, reads a keyword text deck, writes `sondes.csv` (`temps;sonde…`) and a log ending with « FIN NORMALE DU CALCUL ». `exemple/adaptateur/`: `calculer_membre.sh` (folder `$DOSSIER/membres/membre_0042/`, deck from `modele.dat` with `@NOM@` placeholders via `preparer_membre.py`, run, check), `concatener.py` (all native `sondes.csv` → `sorties.npz`, no per-member conversion). `calcul.yaml` runs members with `xargs -P $(nproc)`. Resume after a resource cut (developer: not « my code crashed »): a member is skipped if its log ends with the marker, else redone in an emptied folder. Member folders of iteration k-1 deleted when iteration k starts (k-1 then validated by esmda): only the last 1000 stay (developer: « only the current 1000 until all is OK »). Same numerics as `simulateur_jouet.py` (kept, shared `conduction()`; numbers written with `repr`): results bit-identical, reference unchanged. Cost: ~0.5 s per member, the non-regression test took ~7 min instead of ~20 s (developer: accepted, « tests are not mandatory everytime »). |
| ❌ | Heat capacity in the toy | Dropped (developer decision): with imposed surface temperature and temperature sensors only, scaling k and ρc by the same factor gives identical temperatures, so only their ratio is identifiable. A rear convective exchange breaks this only weakly (≤ 14 K for ±20 %). Worth remembering for the real problem. |
| ✅ | Synthetic data generator | `exemple/generer_donnees.py config.yaml`: draws one truth from the YAML's prior, simulates it, writes noisy measurement files (series ending at different times) and `mesures/parametres_vrais.npz` (one entry per parameter name). Uses `esmda.config.load_prior`. |
| ✅ | One job per ensemble | Submitted by the commands of `calcul.yaml`; `esmda run` waits for them. |
| ✅ | Adapter for netCDF3 codes (2026-12-14) | Rules kept, script replaced 2026-12-16 by `exemple_cdl/adaptateur/preparer_membre.py` (next row), except the scalar filling a whole array: now refused (developer: « if it is a scalar in parameters.npz, it dictates that it is a scalar in cdl file »). Developer: the real code reads netCDF3, « I don't wanna work with this format », so it goes through CDL (`ncdump` / `ncgen -k nc3`); « the most simple thing and most versatile as possible ». `adaptateurs/cdl/preparer_membre.py`: starts from the CDL of a regular case (nothing calibrated); each parameter of the YAML replaces the CDL variable of the same name, everything else copied as is, so calibrating density too = adding it to the prior, nothing else. Scalar: replaces the value, or every value of an array. Curve: the YAML's discretisation wins (developer: base has 5 points, « I wanna discretize with 10 values »): dimension size, abscissa and values replaced; the abscissa is found, not declared: the only other variable on the curve's dimension (developer: no abscissa is shared), else a clear error. Unknown name or wrong size: error. Text substitution rather than `scipy.io.netcdf_file`: changing a dimension size is simple in CDL. Tests in `tests/test_adaptateur_cdl.py`, on the CDL text only: no `ncgen` test (developer decision 2026-12-14: dropped, `ncgen` is not on the PC). |
| ✅ | CDL example: `exemple_cdl/` (2026-12-16) | Replaces `adaptateurs/cdl/` (`preparer_membre.py`, `preparer_membre_annexes.py` and its `ANNEXES`, removed). Developer wanted to « re think everything from scratch », an adapter « not extremely specific », where variables can be added to or removed from the CDL or the text file « in case the code change ». A complete second example, runnable with `esmda run` (developer: option A), around a fake code `code_jouet/conduction1d` (1D wall, k(T), implicit Euler) that reads `membre.cdl` (as text: no `ncgen` on the PC) and `source_term.txt`, and writes a temperature field `champ.csv` (line 1 the node positions, then time and temperature at each node, commas). **CDL** (`default.cdl`, a normal case): a parameter goes into the variable of the same name; every variable is a scalar or a 1D array, with or without abscissa (developer: « no other type of data will ever exist »). Scalar in `parametres.npz` ⇒ scalar in the CDL, else stop; curve ⇒ values, abscissa into the only other variable on its dimension, dimension resized; array without abscissa ⇒ values, only on a dimension of its own, which it resizes; on a dimension shared with another variable it stops, even of the base size (developer, 2026-12-17: « If I give an 1D array although CDL wants 2 1D array, it shouldn't accept »; replaces « may not resize a shared dimension »). Adding a CDL variable = only `config.yaml`. **`source_term.txt`**, written from scratch (developer: « there will never be a default file for the txt file »): line 1 the times, then one row per time, one column per name of `SOURCE_COLUMNS` (`wall_temperature`, `wall_flux`, `h`), commas, no header. At least one column must be given, the others are 0; chosen by parameter name. The combinations are not checked (developer, 2026-12-17: « let's not check the combinations for now, for simplicity of code »): `SOURCE_CASES` (temperature; flux; flux + h, h « can be non zero only when flux is non zero ») removed, the code decides. All the columns given must have the same times (relative 1e-9, for rounding), otherwise the script stops; nothing is interpolated, so a fixed column (`h.txt`) is written on the times of the inverted ones. These times also go into the CDL variable `time_table`. Replaced twice on 2026-12-16/17: first the union of the columns' times, each interpolated on it; then the times of the first column, the others interpolated (developer: « I want the h abscissa to be interpolated to the other column abscissa, not an union of them »); then the developer doubted it: « je sais pas s'il faut interpoler silencieusement et avoir des dépendances farfelues » (which column sets the times depended on its place in `SOURCE_COLUMNS`, and a coarser grid in `config.yaml` silently moved the h step), « peut-être que l'adapter doit vérifier que toutes les variables dans source term ont les mêmes abscisses ». Adding a column = `SOURCE_COLUMNS`. Hypotheses on `default.cdl`, stated by the developer on 2026-12-17 so that the script checks no more than they allow: always produced by `ncdump`, no UNLIMITED dimension (so no « dimension not found » check), variables scalar or 1D, at most two variables on a dimension (a curve and its abscissa: a curve stops only if it is alone on its dimension), values written as floats (int variables are only ever fixed). All checks of a mismatch between `config.yaml` and the CDL are kept, with their message. Columns not inverted are fixed in `config.yaml` (`valeur`, see Parameters), never defaults of the adapter. **Sensors**: the real code writes a field, so `collecter.py` interpolates it at positions declared in `SONDES` (adapter side, as D12). Example: `wall_flux` and `conductivity` inverted, `h` fixed (10 then 100 W/m²/K from 30 s, developer: « value x until a certain time then value y and don't invert it »), `density` fixed. No non-regression reference for it (not asked); `tests/test_exemple_cdl.py`. |
| ✅ | `.npy` files, every iteration kept | X_i and G_i for all i (~18 MB per X for Ne = 2000). |
| ✅ | No failed runs | Every member always produces output. |
| ✅ | Parameters → code input | The user's adapter (placeholders in a data file, etc.) reads `parametres.npz` by parameter name; esmda knows nothing about it (developer decision 2026-12-08: the two worlds only share names). |
| ✅ | Code output abscissa | The code writes `« série ».abscisse` next to each curve in `sorties.npz`: its own time steps (or any abscissa). No output grid in the YAML. |
| ✅ | Series name | "pyrometre" renamed "temperature_de_surface" in the example. |
| ✅ | `parametres.npz` = parameters (2026-12-08, replaces `entree_code.npy` + `parametres.txt`) | Written by esmda: « nom » = physical values, (Ne,) for a scalar, (Ne, n) for a curve; « nom.abscisse » = the curve's abscissa. Names, not positions: no layout file, no ordering mistake possible. |
| ✅ | `sorties.npz` = code outputs (2026-12-08, replaces `sorties_code.npy`, itself formerly `TC.npy`) | Written by the user's commands: « série » (Ne, n) and « série.abscisse » (n,), for each series of the YAML; extra entries ignored. esmda checks presence, shapes, increasing abscissa covering the measurements, NaN; an invalid or truncated file is renamed `sorties.invalide.npz` and recomputed on the next run. No tmp-then-rename needed from the user. |
| ✅ | One folder per iteration | `iteration_1/`, `iteration_2/`… with fixed file names inside; full history kept. |

### Parameters / prior
| | Item | Notes |
|---|---|---|
| ✅ | Generalisation of parameters (2026-12-08) | One parameter type: a curve on a named abscissa grid declared by the user (time, temperature, position…: no grid is special; the name only labels figures). A scalar is a curve of one point (no grid, no kernel). Time-dependent and temperature-dependent curves were already the same thing for esmda. |
| ✅ | Marginal distributions: normale, lognormale, uniforme | Gaussian anamorphosis: ES-MDA updates m, standard normal (correlated along the abscissa); the code gets x point by point: normale x = μ + σm, lognormale x = exp(μ + σm), uniforme x = lo + (hi − lo)Φ(m) (scipy.special.ndtr; scipy available on the developer's cluster). Bounds of `uniforme` always hold. For normale/lognormale μ = band centre, σ = half-band / 1.96 (±1.96σ = exactly 95 %; was band/4, i.e. ±2σ = 95.45 %, changed 2026-12-09 by developer decision, literature-cases incident « 95 % band », now closed: example results changed, non-regression reference regenerated). The example (2 log-normal curves) gives bit-for-bit the same results as the former log-space implementation (ES-MDA is invariant under this per-component affine change). |
| ❌ | Truncated normal | Developer finds it too opaque; not offered. |
| 🕓 | Prior declaration à la PyMC (note 2026-12-08) | Understand why PyMC's way of declaring priors is considered elegant, and whether some of it fits our YAML. |
| 🕓 | Truncated normal vs ES-MDA assumptions (note 2026-12-08) | Full analysis of whether a truncated normal prior breaks ES-MDA's Gaussian assumptions (with and without anamorphosis), before deciding to offer it or not. Currently rejected as too opaque. |
| ✅ | Several abscissas of the same kind | Allowed: e.g. `temperature_1`, `temperature_2`, `temperature_3`, each with its own range and points, one per parameter; or several parameters sharing one abscissa. Nothing special to do. |
| 🕓 | 2D fields | Same principle, but an n × n correlation matrix is too big for n ~ 10⁴: needs another sampling method. Postponed. |
| ✅ | Any number of parameters | One entry per parameter in `parametres`, free names (no spaces), any count; scalars and curves mixed (tested: one scalar alone; two curves + one scalar). |
| ✅ | Nm = sum of grid sizes | 601 + 25 = 626 in the example. |
| ✅ | Three prior styles | "Between A and B" (constant band), "reference ± x %", "reference ± x (in the parameter's units)". Reference read from a file. All three = centre curve + band, same generator. |
| ✅ | Constant uncertainty, one correlation length per parameter | Smooth random curves around the reference. |
| ✅ | Parameters independent in the prior | |
| ✅ | Strict positivity | Log transform for every positive parameter: ES-MDA updates log(x). Standard in the ES-MDA / EnKF literature (log-permeability). |
| ❌ | Softplus bend | Rejected: puts an artificial pile of members near 0 (absurd prior) and a zero-sensitivity region where the linear Kalman update performs poorly. |
| ❌ | Clipping after update | Rejected: common in practice but biased and breaks ensemble statistics. |
| ✅ | All three styles (A–B, ± x %, ± x) | Log-normal whose 95 % band is exactly [lo, hi]; median = √(lo·hi). Error (in French) if lo ≤ 0. **No warning** on the median shift (developer decision). Implemented in `esmda/prior.py`. |
| ✅ | Reference file format | Two-column text (abscissa, value), interpolated linearly onto the grid; must cover the whole grid. |
| ✅ | Sampling is stable whatever the kernel | Square root by eigendecomposition with clipping, never Cholesky; ES-MDA never inverts the prior covariance. |
| ✅ | Kernel per parameter, required in the YAML | `gaussien` (very smooth, ~5 effective modes), `matern52` (~8), `matern32` (~11), `exponentiel` (jagged, ~100 modes for L = 2 s on 10 s). Same length ≠ same roughness across kernels. |
| ✅ | No truncation of eigenvalues | All kept; only negative rounding noise (~1e-13) is set to 0. The "99 %" figure was a diagnostic only. |
| 🕓 | Gaussian anamorphosis | Monotone transform to any marginal (normal-score); generalizes log and logit. |
| ✅ | Meaning of the band | 95 % of curve values inside (±1.96σ, since 2026-12-09; was ±2σ). Hard bounds (uniform) stay 🕓. |
| ✅ | Correlation length | Always given by the user, no default. Longer than the range ⇒ nearly constant curves. |
| ✅ | Abscissas | Section `abscisses`: any number, free names, each `debut`, `fin`, `points` (regular). Optional when there are only scalars. |
| 🕓 | Correlation length varying along the curve | |
| 🕓 | Uncertainty varying along the curve | |
| 🕓 | Monotonicity | |
| 🕓 | Bounds / uniform prior | x = a + (b − a) Φ(z), ES-MDA runs on z. |
| ✅ | Band from mean / standard deviation (normale only) | Decided 2026-12-09 (literature cases incident « prior given as mean / std », now closed). `bande: {moyenne: μ, ecart_type: σ}`, converted to [μ − Z95 σ, μ + Z95 σ] (Z95 = Φ⁻¹(0.975)), so x = μ + σm exactly. Refused for `lognormale` and `uniforme`. `esmda check` shows a normal scalar both ways (band and mean / std). |
| 🕓 | Log-normal prior from mean / standard deviation | Developer 2026-12-09: « We do not accept it for log normal. Maybe one day ». |
| ✅ | Fixed parameters: « valeur » (2026-12-16) | Developer: « we could try moving a parameter or not and just fix its value otherwise », for a scalar, a curve or an array without abscissa, whether the adapter sends it to the CDL or to another file. In `parametres`, `valeur` instead of `loi`, `bande` (and `abscisse`, `noyau`, `longueur_correlation`): a number (scalar), a list of numbers (array without abscissa), or a text file of 1 column (array without abscissa) or 2 columns (abscissa, value: a curve, on the file's own abscissa). Not interpolated onto an `abscisses` grid: developer « it seems specific to the code to interpolate to abscissa. I want it inside adapter and not config ». Written into `parametres.npz` with the shape of an inverted parameter, repeated for every member ((Ne,), (Ne, n) + `nom.abscisse`, or (Ne, n) without abscissa), so the adapter cannot tell fixed from inverted: fixing or inverting is a change in `config.yaml` only. Not in m, never updated; listed by `check`, not drawn by `results`. At least one parameter must be inverted. Files read are part of the resume fingerprint. |
| 🕓 | Inverting an array without abscissa | 2026-12-16. A fixed one is possible (`valeur`); an inverted one would need a prior without kernel (no distance between points: independent values?). No need yet. |

### Data / errors
| | Item | Notes |
|---|---|---|
| ✅ | One sigma per measurement | Decided 2026-12-09 (literature cases incidents « one sigma per series » and « 50 measurements with their own sigma », now closed). `sigma: derniere_colonne`: the file has 3 columns (abscissa, value, sigma), sigma > 0. Explicit on purpose: never inferred from the column count (a future 2D file x, y, value would be misread); 3 columns with a number, or 2 columns with `derniere_colonne`, are refused. Keyword chosen by the developer (over `fichier`, `par_mesure`, `{colonne: 3}`). One sensor per file, always (developer). Polynomial and oscillator cases: same posterior bit for bit as with one series per measurement; oscillator results 483 MB → 10 MB. |
| 🕓 | CODEC (Azadkia & Chatterjee 2021) in `esmda results` | To what extent each scalar is determined by **all the other** scalars together (pairwise ξ misses links like « a + b + c is constrained »). Same principle as ξ (nearest neighbours), ~20 lines of numpy, no new dependency. Developer 2026-12-09: later. |
| 🕓 | Relative sigma | `sigma: {pourcent: p, minimum: s}` (σᵢ = max(p % × |measured valueᵢ|, s)). Left out for now (developer 2026-12-09): the last column covers it. |
| ✅ | Scalar measurement | Decided 2026-12-09 (literature cases incident « scalar measurement needs an abscissa », now closed). In `sorties`, `{valeur: v, sigma: s}` instead of `mesures`; the code writes « nom » with shape (Ne,) and no « nom.abscisse » (an abscissa is refused). `check` lists scalars in its text summary only (no figure panel: developer 2026-12-09, a lone point with error bars added nothing); `results` draws prior/posterior histograms. |
| ❌ | Sensor positions (`position`, `positions.txt`) | Removed (developer decision 2026-12-08): only the user's own code needs them, so they belong to the code's side, not to esmda. |
| ✅ | Outputs on a declared abscissa | Each output series is a curve on an abscissa declared in the YAML, time or anything else: same rule as parameters, the name only affects display. Outputs met so far are time curves. |
| ✅ | 1 to ~10 measured series | Any unit; each with its own abscissas. Section renamed `sorties` (was `donnees`); key `mesures` (was `fichier`). |
| ✅ | Diagonal R_ε, one σ per series | Set in the YAML file. |
| ✅ | Tool builds d (predicted data) | From the full simulated curves: interpolation, truncation, stacking. |
| ✅ | Interpolation | The **simulation** is interpolated onto the measurement times; raw data are kept untouched. |
| 🕓 | Dense sampling with diagonal R_ε | Can make the posterior over-confident. |
| 🕓 | Model error | Only measurement error for now. |
| ✅ | Measurement files | Two-column text (abscissa, value), strictly increasing abscissas, no NaN. The code's curve must cover them (checked when reading `sorties.npz`). Implemented in `esmda/data.py`. |
| ✅ | Building d | Each computed curve is linearly interpolated from its own abscissa at the measurement abscissas; series stacked in YAML order. |
| 🕓 | Optional time window per series | Use only part of a measured series without editing its file. |

### Algorithm
| | Item | Notes |
|---|---|---|
| ✅ | Constant α | The user gives only the number of iterations Na; α = Na at every iteration, so Σ 1/α = 1 by construction. YAML key `esmda > iterations`. |
| ✅ | Ne user-chosen | 1000–2000 expected. |
| ✅ | Smaller-system formulation | Changed 2026-12-09 (developer decision, literature cases incident « cost in Ne² », now closed); was: only Ne × Ne systems, whatever Nd. `esmda_update` now solves (SᵀS + αI) in Nd × Nd when Nd < Ne (never forming an Ne × Ne matrix: m + Xᵀ(Sᵀ ΔM)), else (SSᵀ + αI) in Ne × Ne as before; both are exact rewritings of C_MD (C_DD + αC_D)⁻¹ (test against the explicit Kalman formula for Nd < Ne, Nd > Ne, Nd = Ne). Benchmark (Nm = 626, 8 threads): identical results to ≤ 5e-15 relative, bit-for-bit when Nd ≥ Ne; Ne = 10 000: 13.0 s → 0.03 s and 3.9 GB → 0.1 GB for Nd = 1, 14.0 s → 0.34 s for Nd = 798; Evensen scalar case, full run Ne = 10 000: 127 s → 1.0 s, Ne = 100 000 now 2.7 s. The thermal example (Ne = 1000, Nd = 798) switches branch; non-regression reference unchanged (within its tolerance). |
| ✅ | No localization | Ne ≈ Nm and smooth curves. |
| 🕓 | Monitor ensemble spread | Detect collapse, the sign that localization would be needed. |
| 🕓 | TSVD truncation | Stabilization option. |
| 🕓 | Adaptive α | |
| ✅ | Example sensors stop for physical reasons | 2026-12-09 (developer: « the less hot dies first, this is ridiculous »). Was: each series cut at 1, 0.85, 0.70, 0.55 × the end, by YAML order. Now fixed rules in `exemple/generer_donnees.py`, like the toy physics, no option: every sensor (pyrometer or thermocouple) dies once its true temperature exceeds 1000 K (surface ≈ 21 s, 2.5 mm ≈ 31 s, 5 mm ≈ 47 s, rear survives; developer: same rule for the surface, was « stops at 20 s »). Example data and non-regression reference regenerated (seed 2024). |
| ✅ | `--afficher` on `esmda check` / `esmda results` | 2026-12-09 (developer: `display fig.png` needed, and figures larger than the screen). PNG always written; `--afficher` also opens the figures in matplotlib windows, shrunk to fit the screen (size read with tkinter), returns when they are closed. Without a graphical display (no `ssh -X`): a message, PNG only. |
| ✅ | Offline cluster install | 2026-12-09 (developer's cluster): `python3 -m venv --system-site-packages` + `pip install --no-index --no-deps --no-build-isolation -e .`; `--no-deps` is required (pip otherwise fails on matplotlib's python-dateutil, which it cannot download) and makes `[figures]` / `[test]` no-ops. |
| ❌ | One power of ten per line in the scalar summary | Not retained 2026-12-09 (developer): « +1.99e+03 ± 256 » mixed notation « is not a problem ». |
| ❌ | Noise level of ξ next to the matrix | Not retained 2026-12-09 (developer): not important. The level (≈ 1.3/√Ne at 95 %) is only approximate anyway: asymptotic (n → ∞), valid for independent parameters only, for i.i.d. draws (ES-MDA members are not), and per entry (with 10–15 entries, one exceeds it by chance). |
| 🕓 | Optional decreasing α (`alphas: [...]`, normalised to Σ 1/α = 1) | Literature cases: the oscillator and Theis examples use decreasing α. Developer 2026-12-09: « to be tackled later one day ». |
| 🕓 | Literature review: coverage, limits and variants of ES-MDA | Idea of the developer, 2026-12-10 (« I have no idea of that »): what ES-MDA does well and what it does not (developer's impression: « as soon as we move away from the almost linear Gaussian case, it no longer works »), and the fixes proposed by modified ES-MDA and other ensemble methods; ideas for cases where ES-MDA is not enough. Goal: know where the limits of this code are. Builds on `docs/rapport_cas_litterature.md`; related to « Other ensemble samplers » and the 🕓 algorithm items above. |

### User experience
| | Item | Notes |
|---|---|---|
| ✅ | Single YAML config with comments | French keys. Sections `abscisses`, `parametres`, `sorties`, `esmda` (`esmda/config.py`, example in `exemple/config.yaml`). Errors name the exact location and suggest the closest key on typos. |
| ✅ | YAML sections `sorties` and `esmda` | `sorties` (was `donnees`): one entry per series with `mesures`, `sigma`. `esmda`: `membres`, `iterations` (α = iterations, constant), `graine`, `dossier`. All keys required, no defaults. |
| ✅ | `esmda check` | Plots prior samples before any run. |
| ✅ | All messages in French | |
| ✅ | `esmda results` | After a finished run: summary (scalar parameters: prior → posterior mean ± std [95 % band], truth in or out of the band, posterior dependence matrix (Chatterjee ξ, row → column) for 2 to 6 scalars; curves: figure only; misfit prior → posterior per series) and two figures in the work folder: parameters (prior band, posterior band + median, optional truth via `--verite x.npz` (one entry per parameter name), scalars as histograms, with % of truth points inside the posterior band) and code outputs (prior/posterior simulated bands + measurements, y-axis framed on posterior and data). Refuses an unfinished run. `esmda run` ends by suggesting it. Changed 2026-12-09 (developer, literature cases incidents « no mean / std » and « no view of correlations »): the « largeur » (band width ratio) was dropped as useless; no text summary for curves; `resultats_correlations.png` (pairwise scatter, prior / posterior) for 2 to 6 scalars. Dependence measure: Chatterjee's ξ (developer 2026-12-09, over Pearson and Spearman): any functional dependence, invariant to the distributions, no sign (the scatter plots give the direction), not symmetric; values only in the text summary, the scatter plots have no title (names on the axes); lognormal scalars on a log axis in every figure (check histogram, results histogram, scatter plots), with log-spaced bins; own implementation (general formula with ties, checked against scipy.stats.chatterjeexi) so that no recent scipy is required. Posterior zoom (2026-12-09, developer, literature-case Theis: posterior 120 × narrower than the prior was one line): each scalar has a second histogram panel zoomed on the posterior (one row per scalar), and scatter plots are framed on the posterior; always, no threshold. |
| 🕓 | Web interface for the prior (idea 2026-12-08) | Define parameters (distribution, band, kernel, correlation length) and immediately see sampled curves, to tune a prior interactively before writing the YAML; it could export the `parametres` section. Today `esmda check` and its figure play this role. |
| ✅ | Visual demo: several iterations vs one | Asked by the developer 2026-12-10: something « quite visual » that shows what several ES-MDA iterations bring compared with a single one (Na = 1, plain ensemble smoother). Done: `docs/demo_iterations.py`, all 1D (developer: « the easiest thing is to do it with a 1D function »). `iterations_scalaire.png`: one parameter, d = m + 0.3 m³, σ = 0.5, true m = 1.5, Ne = 2000; one column per step (Na = 1, then the 4 steps of Na = 4, developer request); each column: members before the step and the line ES-MDA fits on them, before → after trajectories of 40 members, histograms of m before (outline) / after (filled) / exact (developer: the overlapping prior and posterior were hard to read). `iterations_bilan.png`: final m vs exact, mean ± std for Na = 1, 2, 4, 8, 16. `iterations_impossible.png`: d = m², bimodal exact posterior at ±1.5; on the symmetric prior the fitted line is flat, nothing moves whatever Na (misfit stays 6.3 σ) and `iterations_exemple.png` (the repo example with Na = 1 vs 4, in memory with the vectorized simulator: misfit per series, posterior band of the worst series). Shown in `docs/guide.md`, section « Pourquoi plusieurs itérations ». Uses `esmda_update` as is; not a test. |
| 🕓 | Simple cases showing the limits of ES-MDA | Idea of the developer, 2026-12-10: simple cases, for users « not at all into statistics », showing that ES-MDA « is not magic » and that ensemble methods cannot do everything. Developer's example: a multimodal posterior, which the developer thinks is out of reach. First case done 2026-12-10: d = m² in `docs/demo_iterations.py` (`iterations_impossible.png`, guide section « Ce que les itérations ne rattrapent pas »); other limit cases still to do. |
| ❌ | `$CONFIG` for the commands, free `code:` section | Literature cases incident « two variants of one case ». Developer 2026-12-09: not tackled for now; one folder per variant (its own `config.yaml` and `calcul.yaml`). Would bend « the YAML does not talk about the code ». |
| ❌ | Non-convergence warning | Added then **removed 2026-12-09 (developer)**: « the sigma thing is really case dependent ». The review showed a single 2-sigma threshold per series is statistically wrong both ways: 53 % false alarms with 20 one-point series of a correct model, no alarm for a 1000-point series with a 3σ bias on 30 % of it; and « increase iterations » does not help in the linear case. esmda prints the misfit per series and lets the user judge. |
| ❓ | Diagnostics per iteration | Candidates: ensemble vs data per series, misfit, parameter quantiles. |

### Validation / repo
| | Item | Notes |
|---|---|---|
| ❌ | Reference case of the ES-MDA core: linear-Gaussian | **Removed 2026-12-09 (developer)**: « tests test code, not prove again things like Σ 1/α ≠ 1 is not good ». Its thresholds were arbitrary (3–5 false failures in 120 seeds, and it missed a Σ1/α = 0.9 bug 7 times in 20). The core is tested by `test_both_formulations_equal_kalman_gain_formula` (exact formula, 1e-8). Same rule removed the statistical prior tests (95 % coverage, flat uniform, positivity) in favour of exact distribution values at m = ±Z95. History: decided 2026-12-08 (simplification branch). `tests/test_core.py`: 1D deconvolution (40 unknowns, smooth Gaussian-covariance prior, 12 noisy local averages). Exact posterior by the Kalman formulas; Emerick & Reynolds (2013) show ES-MDA with Σ1/α = 1 samples it as Ne → ∞ for any Na. With Ne = 2000 and Na = 1, 4, 10: mean within 0.3 σ_post, std within 7 %, correlations within 0.08. The « wrong α (Σ1/α = 4) detected » test was removed 2026-12-09 (developer): esmda sets α = Na, so Σ1/α = 1 by construction, and the workflow's α is checked by `test_files_match_an_in_memory_loop`. Replaces `test_3gauss.py` (not a literature case, and it did not use the package's update). Evensen (2018, Comput. Geosci. 22) has a weakly nonlinear scalar case: a candidate for a nonlinear reference once the paper's exact setup is at hand (full text not accessible here). |
| ✅ | Notation of Emerick & Reynolds (2013) | Decided 2026-12-08. Consensus in the ES-MDA literature: m (parameters), g(m) (forward model), d (predicted data), d_obs, C_D (data-error covariance), α, Ne, Na, Nm, Nd; C_MD, C_DD, d_uc in the update. Files: `m.npy` (was `u.npy`; m is the Gaussian variable, physical values come from the distribution), `d.npy` (was `G.npy`). Code exchange files: `parametres.npz` and `sorties.npz` (were `entree_code.npy` / `x_current.npy` and `sorties_code.npy` / `TC.npy`). |
| ✅ | Minimal dependencies | Runtime: `numpy`, `scipy` (distributions, since 2026-12-08), `pyyaml`. `matplotlib` optional (`[figures]`): without it, `esmda check` / `esmda results` print summaries only. |
| ✅ | End-to-end non-regression (2026-12-08) | `tests/test_non_regression.py` reruns the full example (1000 members, 4 iterations) and compares with `tests/reference/exemple.npz` (rtol 1e-6): misfit per series and iteration, posterior median and 95 % band of every parameter, posterior mean and std of d. Results are never compared from memory. Intentional change: regenerate with `python tests/test_non_regression.py` and justify in the commit. Checked to fail on a 1 % change of α. |
| ✅ | Package layout, branch, README | `esmda/` package + `tests/`, all on `main` (other branches deleted). `README.md` (French) walks a new user through install, the example, plugging in their own code (file contract) and reading results. Split 2026-12-09 (developer: « le README est extrêmement fourni, ça peut faire peur ») into a short `README.md` (~100 lines: what, install on PC and on an offline cluster, the example, the three files) and `docs/guide.md` (the former content, moved). |
| ✅ | Code style (2026-12-16) | Developer decision: « apply pep 8 and 257 and google style guide », « write all the code and comments in English », checked by `ruff` (dev tool only, in the `[test]` extras, and a CI step). Settings in `pyproject.toml`: lines of 79 characters (strict PEP 8, developer's choice over 80 or 100), rules E, W, F, I, N, D with Google docstrings; N803/N806 ignored so maths keeps its letters (C_D, K, G), as the Google guide allows. Identifiers, docstrings and comments in English; everything the user reads stays French (messages, YAML keys, CLI flags, file and npz names, README, guide). No type hints (developer asked; they help only with a type checker). Whole repo converted at once; results bit-identical (example, reference, literature cases, demo figures). The HTML template of `docs/construire_rapport_html.py` moved to `docs/rapport_modele.html` to keep the Python within 79 columns. |
| ✅ | Ne-space update validated | Matches the direct Nd × Nd Kalman-gain formula to 1e-8. |
| 🕓 | Quantitative metrics | Per-mode moments, energy distance / MMD. |
| 🕓 | Sweep Ne, Na, seeds | Separate bias from Monte-Carlo noise. |
| 🕓 | Other ensemble samplers | |
| 🕓 | Diagnostics: outside ES-MDA's domain | Idea of the developer, 2026-12-10: diagnostics telling the user when a case is outside what ES-MDA handles (strong nonlinearity, non-Gaussian or multimodal posterior…). Related to the open « Diagnostics per iteration »; mind the lesson of the removed 2-sigma warning: no case-independent threshold pulled out of a hat. |
