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
    WF --> WF13["❌ No cluster script in the repo:<br/>written by the user on a closed cluster"]
    WF --> WF2["✅ 1 job per ensemble,<br/>launched by the command"]
    WF --> WF3["✅ .npy files,<br/>keep every iteration"]
    WF --> WF4["✅ Python on cluster;<br/>no failed runs"]
    WF --> WF15["🕓 Long process on front-end:<br/>tmux / nohup, centre rules"]
    WF --> WF5["❓ X → code input<br/>(user's transformation)"]
    WF --> WF6["✅ sorties_code.npy (Ne, N, n_t)<br/>entree_code.npy (Ne, Nm)<br/>+ parametres.txt layout"]
    WF --> WF9["✅ One folder per iteration"]
    WF --> WF7["✅ Positions in the YAML;<br/>tool writes positions.txt"]
    WF --> WF8["✅ Extracted rows = time grid,<br/>t = 0 included"]

    PAR --> P1["✅ Any number of curves,<br/>free names, YAML order"]
    PAR --> P2["✅ Each curve on the time<br/>or the temperature grid"]
    PAR --> P3["✅ 3 prior styles: between A and B,<br/>ref ± x %, ref ± x (units)"]
    PAR --> P4["✅ Constant uncertainty,<br/>1 correlation length/param"]
    PAR --> P5["✅ Parameters independent"]
    PAR --> P6["✅ Strict positivity:<br/>log transform (literature standard)"]
    PAR --> P15["✅ All styles: log-normal fitted<br/>to the 95 % band; error if lo ≤ 0"]
    PAR --> P17["✅ Kernel per parameter, required:<br/>gaussien / matern52 / matern32 / exponentiel"]
    PAR --> P18["✅ All eigenvalues kept,<br/>only negative ones set to 0"]
    PAR --> P16["🕓 Gaussian anamorphosis<br/>(any marginal)"]
    PAR --> P7["✅ Band = 95 % of values"]
    PAR --> P13["✅ Correlation length:<br/>always given, no default"]
    PAR --> P8["✅ Temperature grid: user gives<br/>T_min, T_max, n points"]
    PAR --> P9["🕓 Varying correlation length"]
    PAR --> P10["🕓 Varying uncertainty"]
    PAR --> P11["🕓 Monotonicity"]
    PAR --> P12["🕓 Bounds / uniform<br/>(Φ transform)"]

    DAT --> D1["✅ 1 to ~10 series, Kelvin,<br/>own end time each"]
    DAT --> D2["✅ Diagonal R_ε,<br/>1 σ per series"]
    DAT --> D3["✅ Tool interpolates,<br/>truncates, stacks d"]
    DAT --> D4["✅ Sim grid = source grid<br/>(t_end, N points)"]
    DAT --> D5["✅ Interpolate the simulation<br/>onto measurement times"]
    DAT --> D6["🕓 Dense sampling ⇒<br/>over-confidence"]
    DAT --> D7["🕓 Model error"]
    DAT --> D8["✅ Measurement file: 2 columns<br/>(s, K), series ends at last point"]
    DAT --> D9["🕓 Optional time window<br/>per series"]

    ALG --> A1["✅ Constant α = number of<br/>iterations (user gives Na)"]
    ALG --> A2["✅ Ne user-chosen (1000–2000)"]
    ALG --> A3["✅ Ne-space formulation"]
    ALG --> A4["✅ No localization"]
    ALG --> A5["🕓 Monitor spread collapse"]
    ALG --> A6["🕓 TSVD truncation"]
    ALG --> A7["🕓 Adaptive / decreasing α"]
    ALG --> A8["🕓 Localization if needed"]

    UX --> U1["✅ Single commented YAML,<br/>French keys (grilles, parametres)"]
    UX --> U5["✅ YAML sections donnees<br/>and esmda, all keys required"]
    UX --> U2["✅ esmda check:<br/>plot prior samples"]
    UX --> U3["✅ Messages in French"]
    UX --> U4["❓ Diagnostics per iteration"]
    UX --> U6["✅ esmda results:<br/>prior vs posterior, optional truth"]

    VAL --> V1["✅ Reference case: linear-Gaussian<br/>(Emerick & Reynolds 2013)"]
    VAL --> V7["✅ Minimal dependencies:<br/>numpy + pyyaml, matplotlib optional"]
    VAL --> V6["✅ Ne-space update = original<br/>formula (tests pass)"]
    VAL --> V2["✅ Package esmda/ on main,<br/>README for new users"]
    VAL --> V3["🕓 Metrics: moments,<br/>energy distance"]
    VAL --> V4["🕓 Sweep Ne / Na / seeds"]
    VAL --> V5["🕓 Other ensemble samplers"]

    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    classDef open fill:#f8d7da,stroke:#c62828,color:#000
    classDef later fill:#fff3cd,stroke:#b08900,color:#000
    class WF10,WF11,WF12,WF14,P15,P17,P18,U5,D8,WF6,WF7,WF8,WF9,WF1,WF2,WF3,WF4,P1,P2,P3,P4,P5,P6,P7,P8,P13,D1,D2,D3,D4,D5,A1,A2,A3,A4,U1,U2,U3,U6,V1,V2,V6 done
    class WF5,U4 open
    class WF13 rejected
    classDef rejected fill:#e0e0e0,stroke:#757575,color:#000
    class P9,P10,P11,P12,P16,D9,WF15,D6,D7,A5,A6,A7,A8,V3,V4,V5 later
```

## Details

### Workflow
| | Item | Notes |
|---|---|---|
| ✅ | `esmda check` | Summary of parameters, data and run size, plus a figure of prior draws and measured data (`esmda_check.png` next to the YAML). |
| ✅ | `esmda run` instead of init/update | One command runs every iteration: writes `entree_code.npy`, runs the launch commands, waits, reads `sorties_code.npy`, updates. Implemented in `esmda/workflow.py` (internal steps `init`, `compute`, `update`). |
| ✅ | Launch commands in `calcul.yaml`, not in the inversion YAML | User decision (2026-12-08): the command in the inversion YAML felt odd, and an end user should not have to know how the code is launched. `calcul.yaml` sits next to the inversion YAML (or `--calcul`), written once by whoever installs the code: a list of bash commands run in order per ensemble (e.g. `ccc_msub --wait …` then a concatenation script). Environment variables `$DOSSIER`, `$ITERATION`, `$MEMBRES`, `$ITERATIONS`, `$PARAMETRES`, `$POSITIONS`; `python3` = esmda's interpreter. Not part of the resume fingerprint: it can be fixed before resuming. |
| ❌ | `esmda > simulation` with `{dossier}` placeholders | Replaced by `calcul.yaml` (above). The old key is now just an unknown key. |
| ❌ | Separate `esmda init` / `esmda update` commands driven by a user shell script | Tried, then dropped (user decision 2026-12-08): the loop belongs in `esmda run`; only the launch lines are the user's. |
| ✅ | Where `esmda run` runs | On the supercomputer's front-end node. Simulations run on compute nodes. Front-end and compute nodes share the scratchdir, where the work folder lives (`esmda > dossier` can be an absolute path there): no file transfer, the command only submits and waits (e.g. `sbatch --wait`). |
| 🕓 | Long-lived process on the front-end | Run inside tmux/screen or nohup; check the centre's rules on long processes. A killed process is not a problem: re-run `esmda run` to resume. |
| ✅ | Resume | Re-running `esmda run` resumes at the last finished step. No state file: iteration k is finished when `iteration_k/d.npy` exists (written last); the config fingerprint is in `empreinte.txt`. Atomic file writes; per-step random generator seeded by (seed, step), so a resumed run is bit-identical to an uninterrupted one (tested). An existing `sorties_code.npy` is not recomputed. |
| ✅ | Safety | Resume refused if the YAML (except comments), a reference file or a measurement file changed (SHA-256 fingerprint; parameter and series order included). Refuses a non-empty folder that is not an ES-MDA run. Clear errors on command failure, missing `sorties_code.npy`, wrong `sorties_code.npy` shape, missing or invalid `calcul.yaml` (`esmda check` warns about the latter without failing). |
| ❌ | Lock against two simultaneous `esmda run` | Removed (user decision): a robust lock across front-end nodes on a parallel file system is not simple. Documented rule instead: one `esmda run` at a time per folder, not checked. |
| ✅ | Misfit printed at each iteration | Per series: mean over members of the RMS misfit in units of sigma (≈ 1 means fit within noise). |
| ✅ | Posterior always simulated | After the last update, one more ensemble run on the posterior; final misfit printed; `sorties_code.npy` and `d.npy` saved in `iteration_Na/`. Resumable like the other steps. |
| ❌ | Cluster submission script | Removed. The cluster is closed: the user writes the submission script there, and real results never come back here. The repo ships only what runs locally: the toy Python simulator, plugged in by `exemple/calcul.yaml`. The tool's side is the file contract (`entree_code.npy` out, `sorties_code.npy` back, atomic write, commands return when done). |
| ✅ | Toy simulator | `exemple/simulateur_jouet.py` stands in for the user's code + extractor: 1D heat conduction in a 10 mm wall, imposed surface temperature, adiabatic back face, fixed ρc = 2 MJ/(m³·K), implicit scheme vectorized over members (~2 s per ensemble of 1000). Accepts any parameter list, any names: at most one time-grid parameter (surface temperature, else a fixed ramp); each temperature-grid parameter is the conductivity k(T) of one layer (N parameters = N equal layers). Reads `parametres.txt`. Example: `temperature_surface` + `conductivite`, 4 sensors (0, 2.5, 5, 10 mm), full run ~9 s, both recovered (band 3–4 % of prior, truth inside). |
| ❌ | Heat capacity in the toy | Dropped (user decision): with imposed surface temperature and temperature sensors only, scaling k and ρc by the same factor gives identical temperatures, so only their ratio is identifiable. A rear convective exchange breaks this only weakly (≤ 14 K for ±20 %). Worth remembering for the real problem. |
| ✅ | Synthetic data generator | `exemple/generer_donnees.py config.yaml`: draws one truth from the YAML's prior, simulates it, writes noisy measurement files (series ending at different times) and `mesures/parametres_vrais.npy`. Changing the parameter set = edit the YAML and rerun it. Uses `esmda.config.load_parameters` (grids + prior only, no measurement files needed). |
| ✅ | One job per ensemble | Submitted by the commands of `calcul.yaml`; `esmda run` waits for them. |
| ✅ | `.npy` files, every iteration kept | X_i and G_i for all i (~18 MB per X for Ne = 2000). |
| ✅ | No failed runs | Every member always produces output. |
| ❓ | X → code input | The user writes the transformation from `entree_code.npy` (+ `parametres.txt`) to their code's input format. No mention of a specific code (user decision: any code). |
| ✅ | Sensor positions | 1D code: one scalar `position` (y) per series in the YAML. The tool writes `positions.txt` (one value per line, YAML order) for the user's extractor, so the column order always matches. |
| ✅ | Extracted rows vs time grid | Exactly the `temps` grid, t = 0 included; no time column needed. |
| ✅ | Series name | "pyrometre" renamed "temperature_de_surface" in the example. |
| ✅ | `entree_code.npy` = parameters | Written by the tool: one row per member, physical values (> 0), parameters end to end in YAML order. `parametres.txt` (work folder, written by the tool) gives name, grid, first index and count of each parameter, so the user's transformation needs no hard-coded layout. Parameter names may not contain spaces (checked). Read by the user's input transformation. |
| ✅ | `sorties_code.npy` = code outputs (was `TC.npy`, renamed 2026-12-08 to be code-agnostic) | Written by the user's extractor: 3D array (Ne, N series, n_t instants of the `temps` grid), sensors in `positions.txt` order, untruncated. 3D chosen over a flattened 2D row so no flattening order has to be guessed; each axis is checked. |
| ✅ | One folder per iteration | `iteration_1/`, `iteration_2/`… with fixed file names inside; full history kept. |

### Parameters / prior
| | Item | Notes |
|---|---|---|
| ✅ | Any number of parameters | One entry per curve in `parametres`, free names (no spaces), any count (tested with 1, 2 and 50). Each on the `temps` grid (n_t points over [0, fin]) or the `temperature` grid. |
| ✅ | Nm = sum of grid sizes | 601 + 25 = 626 in the example. |
| ✅ | Three prior styles | "Between A and B" (constant band), "reference ± x %", "reference ± x (in the parameter's units)". Reference read from a file. All three = centre curve + band, same generator. |
| ✅ | Constant uncertainty, one correlation length per parameter | Smooth random curves around the reference. |
| ✅ | Parameters independent in the prior | |
| ✅ | Strict positivity | Log transform for every positive parameter: ES-MDA updates log(x). Standard in the ES-MDA / EnKF literature (log-permeability). |
| ❌ | Softplus bend | Rejected: puts an artificial pile of members near 0 (absurd prior) and a zero-sensitivity region where the linear Kalman update performs poorly. |
| ❌ | Clipping after update | Rejected: common in practice but biased and breaks ensemble statistics. |
| ✅ | All three styles (A–B, ± x %, ± x) | Log-normal whose 95 % band is exactly [lo, hi]; median = √(lo·hi). Error (in French) if lo ≤ 0. **No warning** on the median shift (user decision). Implemented in `esmda/prior.py`. |
| ✅ | Reference file format | Two-column text (abscissa, value), interpolated linearly onto the grid; must cover the whole grid. |
| ✅ | Sampling is stable whatever the kernel | Square root by eigendecomposition with clipping, never Cholesky; ES-MDA never inverts the prior covariance. |
| ✅ | Kernel per parameter, required in the YAML | `gaussien` (very smooth, ~5 effective modes), `matern52` (~8), `matern32` (~11), `exponentiel` (jagged, ~100 modes for L = 2 s on 10 s). Same length ≠ same roughness across kernels. |
| ✅ | No truncation of eigenvalues | All kept; only negative rounding noise (~1e-13) is set to 0. The "99 %" figure was a diagnostic only. |
| 🕓 | Gaussian anamorphosis | Monotone transform to any marginal (normal-score); generalizes log and logit. |
| ✅ | Meaning of the band | 95 % of curve values inside (±2σ). Hard bounds (uniform) stay 🕓. |
| ✅ | Correlation length | Always given by the user, no default. Longer than the range ⇒ nearly constant curves. |
| ✅ | Temperature grid | User gives T_min, T_max and the number of points. |
| 🕓 | Correlation length varying along the curve | |
| 🕓 | Uncertainty varying along the curve | |
| 🕓 | Monotonicity | |
| 🕓 | Bounds / uniform prior | x = a + (b − a) Φ(z), ES-MDA runs on z. |

### Data / errors
| | Item | Notes |
|---|---|---|
| ✅ | 1 to ~10 measured series, Kelvin | Each one stops at its own end time. |
| ✅ | Diagonal R_ε, one σ per series | Set in the YAML file. |
| ✅ | Tool builds d (predicted data) | From the full simulated curves: interpolation, truncation, stacking. |
| ✅ | Simulation grid = source-term grid | Regular, defined by t_end and N. |
| ✅ | Interpolation | The **simulation** is interpolated onto the measurement times; raw data are kept untouched. |
| 🕓 | Dense sampling with diagonal R_ε | Can make the posterior over-confident. |
| 🕓 | Model error | Only measurement error for now. |
| ✅ | Measurement files | Two-column text (time in s, temperature in K), strictly increasing times, no NaN. A series ends at its last measurement. All times must lie within [0, fin] of the time grid, otherwise an error. Implemented in `esmda/data.py`. |
| ✅ | Building d | Simulated curves (Ne × time-grid points, one per series) are linearly interpolated at the measurement times and stacked in YAML order. |
| 🕓 | Optional time window per series | Use only part of a measured series without editing its file. |

### Algorithm
| | Item | Notes |
|---|---|---|
| ✅ | Constant α | The user gives only the number of iterations Na; α = Na at every iteration, so Σ 1/α = 1 by construction. YAML key `esmda > iterations`. |
| ✅ | Ne user-chosen | 1000–2000 expected. |
| ✅ | Ne-space formulation | Only Ne × Ne systems are solved, whatever Nd. |
| ✅ | No localization | Ne ≈ Nm and smooth curves. |
| 🕓 | Monitor ensemble spread | Detect collapse, the sign that localization would be needed. |
| 🕓 | TSVD truncation | Stabilization option. |
| 🕓 | Adaptive α | |

### User experience
| | Item | Notes |
|---|---|---|
| ✅ | Single YAML config with comments | French keys. Sections `grilles` and `parametres` done (`esmda/config.py`, example in `exemple/config.yaml`). Errors name the exact location and suggest the closest key on typos. |
| ✅ | YAML sections `donnees` and `esmda` | `donnees`: one entry per series with `fichier`, `sigma`, `position`. `esmda`: `membres`, `iterations` (α = iterations, constant), `graine`, `dossier`. All keys required, no defaults. |
| ✅ | `esmda check` | Plots prior samples before any run. |
| ✅ | All messages in French | |
| ✅ | `esmda results` | After a finished run: summary (posterior/prior 95 % band width per parameter; misfit prior → posterior per series) and two figures in the work folder: parameters (prior band, posterior band + median, optional truth via `--verite x.npy`, Nm values in `entree_code.npy` order, with % of truth points inside the posterior band) and code outputs (prior/posterior simulated bands + measurements, y-axis framed on posterior and data). Refuses an unfinished run. `esmda run` ends by suggesting it. |
| ❓ | Diagnostics per iteration | Candidates: ensemble vs data per series, misfit, parameter quantiles. |

### Validation / repo
| | Item | Notes |
|---|---|---|
| ✅ | Reference case of the ES-MDA core: linear-Gaussian | Decided 2026-12-08 (simplification branch). `tests/test_core.py`: 1D deconvolution (40 unknowns, smooth Gaussian-covariance prior, 12 noisy local averages). Exact posterior by the Kalman formulas; Emerick & Reynolds (2013) show ES-MDA with Σ1/α = 1 samples it as Ne → ∞ for any Na. With Ne = 2000 and Na = 1, 4, 10: mean within 0.3 σ_post, std within 7 %, correlations within 0.08; wrong α (Σ1/α = 4) detected. Replaces `test_3gauss.py` (not a literature case, and it did not use the package's update). Evensen (2018, Comput. Geosci. 22) has a weakly nonlinear scalar case: a candidate for a nonlinear reference once the paper's exact setup is at hand (full text not accessible here). |
| ✅ | Notation of Emerick & Reynolds (2013) | Decided 2026-12-08. Consensus in the ES-MDA literature: m (parameters), g(m) (forward model), d (predicted data), d_obs, C_D (data-error covariance), α, Ne, Na, Nm, Nd; C_MD, C_DD, d_uc in the update. Files: `m.npy` (was `u.npy`; m is in log space, as log-permeability is in Emerick & Reynolds), `d.npy` (was `G.npy`), `entree_code.npy` = exp(m) (was `x_current.npy`, the user's old script name), `sorties_code.npy` (was `TC.npy`). |
| ✅ | Minimal dependencies | Runtime: `numpy`, `pyyaml`. `matplotlib` optional (`[figures]`): without it, `esmda check` / `esmda results` print summaries only. |
| ✅ | Package layout, branch, README | `esmda/` package + `tests/`, all on `main` (other branches deleted). `README.md` (French) walks a new user through install, the example, plugging in their own code (file contract) and reading results. |
| ✅ | Ne-space update validated | Matches the direct Nd × Nd Kalman-gain formula to 1e-8. |
| 🕓 | Quantitative metrics | Per-mode moments, energy distance / MMD. |
| 🕓 | Sweep Ne, Na, seeds | Separate bias from Monte-Carlo noise. |
| 🕓 | Other ensemble samplers | |
