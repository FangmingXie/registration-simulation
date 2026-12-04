# registration-simulation

Central question: **can we align the same GCaMP signals ex vivo and in vivo?** Simulations decide how to match each in vivo
two-photon GCaMP cell to its ex vivo GCaMP readout (mRNA probe or antibody; thin sections or thick expanded slabs, with
DAPI and FISH), before committing to a wet-lab design.

Key questions (details in the pre-plan):
- How parallel must the cut be?
- How good must the starting pose be?
- Dense or sparse labelling under local tissue deformation?
- How good must the ex vivo GCaMP readout be?
- Are per-cell match confidences calibrated?
- Which QC metrics predict errors?
- Thin sections or a thick slab?

- Pre-plan: [`plan/oldplan/00.preplan.md`](plan/oldplan/00.preplan.md)
- Executable plan: [`plan/oldplan/01.executable_plan.md`](plan/oldplan/01.executable_plan.md); Phase 0b plan: [`plan/oldplan/02.matching_only_plan.md`](plan/oldplan/02.matching_only_plan.md); reports:
  [`report/01.phase0_report.md`](report/01.phase0_report.md), [`report/02.matching_only_report.md`](report/02.matching_only_report.md)
- Hub page (ideas, literature, log): `research-hub/projects/registration-simulation/`

Status: Phase 0 and 0b done; reports in `report/`.

```bash
conda run -n registration-simulation python -m pytest -q tests
cd scripts && conda run -n registration-simulation python 00.tool_checks.py && conda run -n registration-simulation python 01.simulate_example.py
```
