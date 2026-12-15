# Next steps (handoff, updated 2026-12-15 after merging #13 phases A–B)

Where the work stands and what to do next. Update this file whenever a step lands.

## 1. Where things are

| Item | State |
|---|---|
| `main` (GitHub) | everything is merged: lineage #23, save/load #8, presets #9, photon-photon #20, time tiers #10, CMB background (#12 item), wavelengths #18, and #13 phases A and B with the approved design (`docs/design/13-explicit-electrons.md`). Full suite: 513 passed, 9 skipped; slow preset tests pass |
| Branches | only `main`; no open feature branches |
| #13 explicit electrons | design approved (option B); phases A (electron states, ionisation, recombination, H lines) and B (configurations, derived valence, anions) merged; phases C–D to do; issue stays open until phase D |

## 2. Setting up on a new machine

```bash
git clone git@github.com:billymahmood/universesimulator.git
cd universesimulator
python -m pip install -r requirements.txt
python -m pytest -q
python -m pytest -q -m slow
```

The plain suite should give 513 passed, 9 skipped. The slow run (`-m slow`) takes about 60–80 s and should give 2 passed. Four tests skip without `numba`, which is optional.

## 3. Immediate next steps

1. **Start #13 phase C** on a new branch, `feat/electrons-c` (below).
2. **#24 dative bonds** is open: it removes the D3 table exception for Ti, Fe and Ni. It needs a design decision on bond energies (measured data only, or a derived estimate) before code; see the issue.

## 4. Then: #13 phase C (electron-pair bonds), 1–2 weeks

From §5–§6 of [the design](design/13-explicit-electrons.md):
- **Bond lengths:** add measured homonuclear r_e (CRC; H₂ = 74.1 pm), with Schomaker–Stevenson for A–B. This replaces rc_A + rc_B in `chemistry.py`, so H₂ settles at 74 ± 2 pm (#13 criterion 3).
- **Bond breaking by energy:** homolytic (two radicals) versus heterolytic (ion pair), whichever costs less: D versus D + IE(A) − EA(B). H₂ should split into two neutral atoms (#13 criterion 4).
- **Ionic bonds:** an electron transfers when IE(A) − EA(B) − e²/(4πε₀ r) < 0 at contact. Phase B already has the energy-gated transfer in collisions.
- **Screened ion–ion Coulomb force** (Debye length from the local electron gas), retiring `thermal.plasma_repulsion_factor`.
- **Mutual neutralisation** of anion–cation pairs.

Then phase D: spectral lines for more elements where NIST A values exist, and the photo-ionisation hook for #21.

## 5. After #13

| Order | Issue | Notes |
|---|---|---|
| 1 | #14 multi-bond reactions | needs a design plan approved first (`needs-architect`) |
| 2 | #15 stereochemistry | design plan first; lone pairs from #13 phase B feed its angles |
| 3 | #6 emergent life | after #13, #14 and #15 |
| any time | #19 scattering, #21 wavelength-dependent absorption | unblocked by #18. Their issue texts say "#06" and "#01" for wavelengths and electrons; those mean #18 and #13 |
| any time | #16 lensing, #17 volumetric rendering | standalone, `needs-architect` |
| any time | #24 dative bonds | removes #13's D3 exception; settle the bond-energy question first; helps #15 (coordination geometry) |
| — | #12 | umbrella; closes when #16 and #17 are done. Its CMB checkbox on GitHub isn't ticked yet |

## 6. How work has been run (conventions)

- **One issue per branch:** `feat/<name>` off `main`.
- **Audit before reporting:** run `python -m pytest -q` (and `-m slow` when presets or physics change), then check the change line by line against every acceptance criterion in the issue and report them in a table. List judgement calls and anything not verified, for example the GUI.
- **Landing:** commit with `closes #N` (or `refs #N` for one phase of a multi-phase issue), fast-forward `main`, push `main`, confirm the issue closed, and delete the branch. No PRs; work merges straight to `main`.
- **Issues tagged `needs-architect`:** get a design plan approved before writing code. Keep the plan in `docs/design/`.
- **Physics rules:** see [PHILOSOPHY.md](../PHILOSOPHY.md). Measured data goes in with its source; don't hard-code outcomes.
