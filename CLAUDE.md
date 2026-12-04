# CLAUDE.md

Simulations to decide how to register cells between ex vivo tissue (thin sections or thick expanded slabs, FISH) and
in vivo two-photon volumes: label sparsity, section thickness, warp model, assignment and confidence calibration.
Hub page (ideas, literature, log): `research-hub/projects/registration-simulation/`.
Current guidance: `plan/03.trufact_guidance_plan.md` (priorities after rereading TRU-FACT). Superseded plans, including the
pre-plan `plan/oldplan/00.preplan.md`, are in `plan/oldplan/`.

## Repository Structure

```
registration-simulation/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── data/                  # small tracked inputs only (e.g. measured density tables)
├── local_data/            # local/large data (gitignored)
│   ├── res/                  # results (computed data - csv, parquet, npz, etc)
│   └── fig/                  # visualization (png, html, etc)
├── plan/                  # current plans, NN.<name>_plan.md; superseded ones in plan/oldplan/
├── report/                # implementation and results write-ups, NN.<name>_report.md matching the plan number
├── scripts/               # standalone scripts, one per experiment, NN.<name>.py
│   └── common.py          # shared utilities for scripts
└── src/
    └── regsim/            # reusable code: simulator, registration methods, matching, metrics
```

## Git Branches

- `main`: active development branch

## Git Configuration

- user.name: FangmingXie
- user.email: fmxie1993@gmail.com

## Environment

- Conda env: `registration-simulation` (convention: the env is named after the repo). Run every script with
  `conda run -n registration-simulation`. The env is not created yet; ask before creating it (see "Installing a package").
- For heavy-lifting scripts, run unbuffered at both levels so output streams in real time:
  `conda run --no-capture-output -n registration-simulation python -u <script>.py`

## .gitignore Notes

- `local_data/` is gitignored (results, figures, any real data)
- `env/` is gitignored (package-list snapshots)

## Simulation conventions
- **Seed everything.** Every script takes a seed (or list of seeds) defined at the top, and saves it with the results.
- **Ground truth travels with the data.** Simulated datasets keep true correspondences and true transforms, so every
  method is scored against them (precision, recall, calibration of confidence).
- **Parameters at the top, in physical units** (µm, cells/mm³, degrees), named with their units (e.g. `DENSITY_PER_MM3`).
- **Literature-derived parameter values are cited** in a comment (paper + what was measured). Values that are guesses
  are marked `# GUESS` so they can be checked.
- In reports, separate results from interpretation; mark unverified claims as such.
- **This repo is public.** Never commit real imaging data, or content from unpublished sources (grants, manuscripts, unpublished data). Those stay in the private hub (`research-hub/projects/registration-simulation/notes/`).

## coding styles
- Define all file paths (input and output files) in the beginning of each script as much as possible. Capitalize the variables that store these file paths.

**Simplify Relentlessly**: Remove complexity aggressively - the simplest design that works is usually best

#### Fail-Fast, No Fallbacks
- **No Silent Fallbacks**: Code must fail immediately when expected conditions aren't met. Silent fallback behavior masks bugs and creates unpredictable systems.
- **Explicit Error Messages**: When something goes wrong, stop execution with clear error messages explaining what failed and what was expected.
- **Example**: `raise ValueError(f"Required model {model_name} not found")` instead of falling back to first available model.

### ⚠️ **IMPORTANT: New Project - Breaking Changes Encouraged**

**This is a new codebase** with no external users. This means:

- **Breaking changes are encouraged** when they follow best practices
- **No backward compatibility constraints** - optimize for clean architecture
- **Clean module organization** - each module has a single, clear purpose

This approach ensures the codebase remains maintainable and forces explicit dependencies that make the architecture clear to all developers.

## Claude Code Automation Rules
- When operating in Plan Mode, ALWAYS save the finalized implementation plan as a distinct markdown file under the `plan/` folder before concluding the turn.
- Never execute modifications while Plan Mode is toggled active.

## ⚠️ **IMPORTANT: Installing a package
- do not attempt to install new packages without asking permission explicitly.
- before installing anything new, save a copy of the current package list under `env/`.
- always try using conda first, and pip later.
