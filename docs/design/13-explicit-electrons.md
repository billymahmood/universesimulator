# Design: electrons (#13)

Status: **approved 2026-12-11 (option B)** · phases A and B implemented (`sim/electrons.py`) · Issue: [#13 Explicit electron particles](https://github.com/billymahmood/universesimulator/issues/13) · Blocks: #14, #15, #6 · Related: #18 (done), #19, #21

## 1. Summary

Issue #13 proposes classical electron particles: each electron is integrated like an atom, held to its nucleus by a Coulomb force. Measured against this codebase, that design cannot meet its own acceptance criteria. The blockers are performance, the unit calibration, and a physical one: classical mechanics cannot produce a covalent bond.

This document recommends a different way to make electrons first-class:

- **Bound electrons are quantum states of each atom**, not integrated particles. That is the Born–Oppenheimer separation the issue itself cites, taken to its limit.
- **Free electrons are a quasi-neutral gas.** Ions carry a charge and feel a Debye-screened Coulomb force, and electrons recombine at the measured rates.
- **Chemistry is derived from the electron configuration:** bonding capacity, ion charge, lone pairs, ionisation and spectral lines all come from it. `max_bonds` stops being an input and becomes a regression check.

It delivers everything #13 is *for* (real ionisation, electron-pair bonds, ions, spectral lines, and lone pairs for #15) at negligible runtime cost. Two of the six acceptance criteria are written for orbiting classical electrons, so they need rewording (§7).

## 2. What the current code does

| Concern | Today | Where |
|---|---|---|
| Valence | `Element.max_bonds`, a hand-entered table | `sim/elements.py`; read in `chemistry.py` (bond gating, bond order) and `reactions.py` (free valence) |
| Ionisation | `ionized` bool: KE > first IE × `ionization_energy_scale`, recombination below a fraction of that | `World._update_ionization`; read by `chemistry`, `thermal` (`plasma_repulsion_factor`), `vdw`, `states`, `viewer` |
| Ion forces | none; ionised pairs get extra thermal pressure (`plasma_repulsion_factor`) | `sim/thermal.py` |
| Bond length | r_eq = rc_A + rc_B (Cordero covalent radii); H–H = 62 pm against the measured 74 pm | `sim/chemistry.py` |
| Photon energy | equal-energy packets with Planck-sampled wavelengths (#18); no line emission | `sim/photons.py`, `sim/spectra.py` |

`max_bonds` appears on 16 lines across 6 test files.

## 3. Units: what the existing calibration implies for electrons

`thermal.ionization_energy_scale = 36770` sim-energy per eV is the simulator's one link between chemistry and real energy. Given mass in amu and length in pm (both already used), it fixes the time unit:

| Quantity | Value in sim units | Note |
|---|---|---|
| 1 sim-second | **19.5 fs** | so `time_step` 0.02 = 0.39 fs, a normal MD timestep |
| Speed of light | 5.85 × 10⁶ SU/s | `speed_of_light_sim` is 20 000, 293× slower |
| H 1s electron speed (αc) | 42 700 SU/s | 21× `max_velocity` (2000), 2× `speed_of_light_sim` |
| H 1s orbit period | 0.0078 sim-s | 0.39 of one step |
| Coulomb constant e²/4πε₀ | 5.3 × 10⁷ sim-energy·SU | |
| Lyman-α lifetime (1/A) | 1.6 ns = 82 000 sim-s | about 4 × 10⁶ steps |

## 4. Options

### A. Classical electron particles (the issue as written)

| Criterion | Verdict |
|---|---|
| Atom stability | Needs an artificial floor at the Bohr radius. Classical orbits radiate, and the issue's own risk list says so. |
| H₂ at 74 pm from electron dynamics | **Not achievable.** Covalent bonding is quantum exchange; classical point charges have no stable molecular bond (Earnshaw's theorem). It would need a hand-made attraction, which goes against PHILOSOPHY.md. |
| Speed | An orbit is 0.39 of a step, so electrons need about 130 substeps per step. With about 2 charges per H atom, N² Coulomb × 130 substeps puts a 1000-atom run at several seconds per step (today: about 65 ms). |
| Units | Electrons would move faster than `speed_of_light_sim` and would be crushed by the `max_velocity` saturation, so both would need recalibrating sim-wide. |

### B. Quantised electron states plus a free-electron gas (recommended)

Each atom carries its bound-electron count and excitation level. Configuration, unpaired electrons, lone pairs and charge are *derived* from those plus Z, using the aufbau order and Hund's rule, which are the physics rather than a table. Every transition (ionise, recombine, excite, relax, bond, transfer an electron) is decided by comparing measured energies. Freed electrons join a quasi-neutral gas: ions feel a Debye-screened Coulomb force and recombine at measured rate coefficients.

Cost is O(n) integer bookkeeping plus O(n_ions²) screened Coulomb. There are no new timestep constraints, and the existing units are untouched.

### C. Option B now, plus an optional "atom lab" later

Option B, followed later by a separate small-N module that integrates electrons as wave packets using the electron force field (eFF; Su & Goddard 2007, PRL 99, 185003). It runs in atomic units for a handful of atoms and literally shows a stable 1-electron H atom and an H₂ bond, within eFF's known approximations. It would be a demo and validation tool, not part of the universe loop. eFF's numbers for H and H₂ would need checking when prototyping. Estimate: 1–2 weeks, and not required for #14/#15/#6.

**Decision (D1): B is approved. C may become its own follow-up issue later.**

## 5. Option B in detail

### 5.1 Data model (per particle, grown, swapped and saved like `composition`)

| Array | Type | Meaning |
|---|---|---|
| `bound_electrons` | int16 | electrons bound to this nucleus; neutral atom = Z |
| `excitation` | int8 | principal quantum number of the outermost electron above its ground shell (0 = ground) |

Derived on demand, never stored:
- `charge = Z − bound_electrons`
- configuration (e.g. `1s² 2s² 2p⁴`)
- unpaired electrons and lone pairs
- bonding capacity

`ionized` becomes `charge > 0`, keeping the property name so `thermal`, `vdw`, `states` and `viewer` keep working.

### 5.2 Measured data to add (all sourced, per PHILOSOPHY.md)

- **Successive ionisation energies** for every element in the table (NIST ASD), replacing the single first-IE column.
- **Electron affinities** (NIST / CRC), for anions such as H⁻, O⁻ and Cl⁻.
- **Promotion energies** s² → sp for Be, B, C, Mg, Al, Si and Ca (NIST ASD levels; for example C 2s²2p² ³P → 2s2p³ ⁵S ≈ 4.18 eV).
- **Hydrogenic levels** E_n = −13.6 eV · Z_eff²/n², with Z_eff from Slater's rules. This is exact for H, which is where #13's spectral-line criteria live.
- **Einstein A coefficients** for the H Lyman and Balmer lines (NIST).
- **Measured homonuclear bond lengths** r_e(X–X) (CRC; H₂ = 74.1 pm), with Schomaker–Stevenson for A–B. This replaces rc_A + rc_B.
- **Case-B radiative recombination coefficient** α_B(T) (Osterbrock & Ferland 2006).

### 5.3 Valence from the configuration (replaces `max_bonds`)

Bonding capacity = unpaired electrons in the best-paying configuration. A ground-state atom may *promote* one s electron into p when the extra bonds it can then form pay for the promotion energy. That is why carbon is tetravalent and not divalent. The rule is decided energetically at bond-formation time, not tabulated.

Against today's table, Hund's rule plus promotion reproduces `max_bonds` for every element from H to Ca. (The one exception is Be8, a nuclear transient listed with 0, which would derive the same value as Be.) **It differs for the transition metals:** Ti, Fe and Ni are 6 in the table, while their unpaired d electrons give 2–4. Coordination chemistry up to 6 needs dative bonds, which v1 does not model. **Decision (D3): d-block elements keep their table `max_bonds` until dative bonds exist;** every other element uses the derived valence. The code must name this exception in a comment that links an issue for dative bonds, per PHILOSOPHY.md.

### 5.4 Processes, each gated by measured energies

| Process | Trigger | Result |
|---|---|---|
| Collisional ionisation | pair centre-of-mass KE > next IE of either partner | `bound_electrons −= 1`; energy taken from the pair; electron joins the gas |
| Collisional excitation (H first) | pair CM KE > ΔE(n → n′) | `excitation` set; energy taken |
| Radiative relaxation | probability A·dt·`radiative_rate_scale` per step (default 1.0, real lifetimes; see D4) | photon emitted at λ = hc/ΔE (#18 machinery), so Lyman-α comes out at 121.6 nm |
| Radiative recombination | probability α_B(T)·n_e·dt, with n_e from local ion density | `bound_electrons += 1`; recombination photon |
| Photo-ionisation | photon E > IE on absorption | electron freed (couples to #21 and Strömgren spheres) |
| Covalent bond | unpaired electrons on both atoms (after any paying promotion) | bond order = shared pairs; Morse from measured D and r_e |
| Bond breaking | stretched past threshold | homolytic (two radicals) vs heterolytic (ion pair), whichever costs less: D vs D + IE(A) − EA(B). For H₂ that is 4.5 eV vs 17.3 eV, so two neutral H atoms, emergently |
| Ionic bond / electron transfer | IE(A) − EA(B) − e²/(4πε₀ r) < 0 at contact | A⁺ + B⁻, held by Coulomb |
| Ion–ion force | net charges | Coulomb screened by the electron gas, exp(−r/λ_D)/r. This replaces `plasma_repulsion_factor` |

### 5.5 Other modules touched

| Module | Change |
|---|---|
| `chemistry.py` | bond gating and order from derived valence |
| `reactions.py` | free valence from derived valence |
| `thermal.py` | drop `plasma_repulsion_factor` |
| `states.py` | plasma = charge > 0 |
| `photons.py` | line emission and photo-ionisation |
| `timetiers.py` | ionisation, recombination and excitation count as events |
| `persistence.py` | two new arrays (schema v2, v1 snapshots migrate as neutral ground-state atoms) |
| `viewer.py` | inspect panel shows configuration, charge and excitation |
| Presets | unchanged |

## 6. Phasing

Each phase is one commit referencing #13, with tests and the full suite green.

| Phase | Scope | Estimate |
|---|---|---|
| **A. Electron state + ionisation** ✓ done | arrays; successive IEs; collisional ionisation and recombination; `ionized` derived; hydrogenic levels; excitation and Lyman/Balmer emission for H | 1–2 weeks |
| **B. Configurations** ✓ done | aufbau and Hund; promotion; electron affinities and anions; derived valence; `max_bonds` demoted to a cross-check | 1–2 weeks |
| **C. Electron-pair bonds** | bond gating from configuration; homolytic vs heterolytic breaking; measured r_e (H₂ at 74 pm); ionic transfer; screened ion Coulomb, retiring `plasma_repulsion_factor` | 1–2 weeks |
| **D. Photon coupling** | relaxation lines for more elements where NIST A values exist; photo-ionisation hook for #21 | about 1 week |
| *(E. optional, own issue)* | eFF atom lab | 1–2 weeks |

## 7. Acceptance criteria: mapping and rewording (applied to #13)

| #13 criterion as written | Under option B |
|---|---|
| Neutral H in vacuum is stable, "1 nucleus + 1 orbiting electron, no collapse" | **Reword:** a neutral H in vacuum stays neutral and in its ground level indefinitely; stability comes from quantisation instead of being imposed. (Met literally only by the optional eFF lab.) |
| Ionised H experiences zero Coulomb force from itself | ✓ as written |
| Two H atoms form a shared-electron configuration at the H₂ bond length (~74 pm) | **Reword:** two H atoms bond by sharing their unpaired electrons, and the bond settles at 74 ± 2 pm (measured r_e, not rc sum). |
| A breaking H₂ releases H + H⁻ or two neutrals, emergent from electron dynamics | ✓ chosen by energy: homolytic, giving two neutral H |
| Excited H emits Lyman-α (121.6 nm) on relaxing | ✓ as written |
| Existing `max_bonds` tests pass or are migrated | ✓ migrated to derived-valence tests; `max_bonds` kept as a cross-check |

## 8. Decisions (approved 2026-12-11)

- **D1. Architecture:** option B. Option C (eFF atom lab) can be a separate issue later.
- **D2. Free electrons:** a quasi-neutral background gas, not explicit particles. #19's Compton scattering will use the gas density.
- **D3. Transition metals:** d-block elements (Ti, Fe, Ni) keep their table `max_bonds` until dative bonds exist ([#24](https://github.com/billymahmood/universesimulator/issues/24)); all other elements use derived valence.
- **D4. Radiative lifetimes:** real Einstein A values by default, plus a documented `radiative_rate_scale` setting (default 1.0) that multiplies every radiative rate to speed relaxation up for demos.
- **D5. Issue text:** #13's acceptance criteria are reworded on GitHub as in §7.

~~**Parked:** implementation starts only once #8 (save/load) and #9 (presets) are merged.~~ Both were already merged; phase A started 2026-12-11.

## 9. Risks

- **Ion Coulomb forces are long-range and strong:** about 7 eV between unit charges 200 pm apart. Debye screening bounds them, but the plasma regime of the early universe needs a stability check against the current `time_step`.
- **Bond-energy bookkeeping must stay conservative** when promotion energy is paid or recovered. Tests must check the energy balance per event.
- **Existing presets may change behaviour** (for example, how quickly the soup bonds) once valence and bond lengths come from data. The slow preset tests will show it.
