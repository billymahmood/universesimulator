# Next steps (handoff, 2026-12-11)

Where the work stands and what to do next. Update this file whenever a step lands.

## 1. Where things are

| Item | State |
|---|---|
| `main` (GitHub) | at `62019bd`: lineage #23, save/load #8, presets #9, photon-photon #20, time tiers #10, CMB background (#12 item) and wavelengths #18 are all merged and closed |
| `feat/electrons-a` (GitHub) | **not merged yet.** Two commits on top of `main`: the approved #13 design (`docs/design/13-explicit-electrons.md`) and #13 phase A (`sim/electrons.py`). Full suite passes (474 passed, 9 skipped) and the slow preset tests pass |
| #13 explicit electrons | design approved (option B); phase A done on the branch; phases B–D to do |

## 2. Setting up on a new machine

```bash
git clone git@github.com:billymahmood/universesimulator.git
cd universesimulator
git fetch origin
git checkout feat/electrons-a
python -m pip install -r requirements.txt
python -m pytest -q
python -m pytest -q -m slow
```

The plain suite should give 474 passed, 9 skipped. The slow run (`-m slow`) takes about 80 s and should give 2 passed. Four tests skip without `numba`, which is optional.

## 3. Immediate next step

**Merge `feat/electrons-a` into `main`** once you're happy with phase A:

```bash
git checkout main
git merge --ff-only feat/electrons-a
git push origin main
git push origin --delete feat/electrons-a
```

Phase A commits reference #13 but don't close it. #13 stays open until phase D.

## 4. Then: #13 phase B (electron configurations), 1–2 weeks

From §6 of [the design](design/13-explicit-electrons.md):
- **Configurations:** derive each atom's configuration from Z and `bound_electrons` using the aufbau (Madelung) order, then unpaired electrons and lone pairs by Hund's rule.
- **Promotion:** an s electron moves to p when the extra bonds pay for it. Add NIST promotion energies for Be, B, C, Mg, Al, Si and Ca.
- **Anions:** add electron affinities (NIST / CRC) so anions such as H⁻, O⁻ and Cl⁻ exist.
- **Valence:** derived valence replaces `Element.max_bonds` in `chemistry.py` and `reactions.py`.
  - **Decision D3:** d-block elements (Ti, Fe, Ni) keep their table `max_bonds` until dative bonds exist. Name that exception in a code comment that links an issue.
  - **Regression check:** keep `max_bonds` as a test. Derived valence must equal it for every element from H to Ca.
- **Tests:** migrate the 16 `max_bonds` lines in the 6 test files listed in design §2.

Then phase C (electron-pair bonds, H₂ at 74 pm, ionic transfer, screened ion Coulomb replacing `plasma_repulsion_factor`), then phase D (more spectral lines, the photo-ionisation hook for #21). Details are in design §5–§6.

## 5. After #13

| Order | Issue | Notes |
|---|---|---|
| 1 | #14 multi-bond reactions | needs a design plan approved first (`needs-architect`) |
| 2 | #15 stereochemistry | design plan first; lone pairs from #13 phase B feed its angles |
| 3 | #6 emergent life | after #13, #14 and #15 |
| any time | #19 scattering, #21 wavelength-dependent absorption | unblocked by #18. Their issue texts say "#06" and "#01" for wavelengths and electrons; those mean #18 and #13 |
| any time | #16 lensing, #17 volumetric rendering | standalone, `needs-architect` |
| — | #12 | umbrella; closes when #16 and #17 are done. Its CMB checkbox on GitHub isn't ticked yet |

## 6. How work has been run (conventions)

- **One issue per branch:** `feat/<name>` off `main`.
- **Audit before reporting:** run `python -m pytest -q` (and `-m slow` when presets or physics change), then check the change line by line against every acceptance criterion in the issue and report them in a table. List judgement calls and anything not verified, for example the GUI.
- **Landing:** commit with `closes #N` (or `refs #N` for one phase of a multi-phase issue), fast-forward `main`, push `main`, confirm the issue closed, and delete the branch. No PRs; work merges straight to `main`.
- **Issues tagged `needs-architect`:** get a design plan approved before writing code. Keep the plan in `docs/design/`.
- **Physics rules:** see [PHILOSOPHY.md](../PHILOSOPHY.md). Measured data goes in with its source; don't hard-code outcomes.
