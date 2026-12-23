# AGENTS.md

Guide for agents working in this repository. Read `README.md` for the study itself.

## What this is

A Paperflow study (`STUDY.yaml`, name `asr-time-compression`): whether time-compressing audio before Whisper ASR saves enough time to justify the accuracy loss. The repository root is the study root, laid out as Paperflow expects. Study structure and objects are managed with the `paperflow` CLI.

## Required skills

This study requires the paperflow Skill Kit. The requirement is the `skillKits` list of `.hagicode/project.yaml`, which HagiCode reads for every session that selects this repository and which it turns into the Kits that load:

```yaml
skillKits:
  - hagicode-extend: { workflow: local-hub-source }
  - paperflow-org:paperflow
```

The paperflow Kit is the scan Kit HagiCode builds from the paperflow repository's `skills/` folder once that repository is registered as a skill base, including the third-party copies in `skills/third-party/` (upstream commits and licenses in its `UPSTREAM.yaml`). A scan Kit loads in a session only when a selected repository declares it like this, by id or by name. The name `paperflow-org:paperflow` comes from paperflow's own `.hagicode/kit.yaml` and is the same on every machine; do not declare the Kit by its id (`scan-<baseId>`), which differs from machine to machine. Declaring a scan Kit, by name or id, needs a HagiCode server built from hagicode-core `0d158fa0` (2026-12-21) or later; an older server ignores the entry.

Do not install these skills on the machine separately, with `npx skills add`, by copying folders into an agent's skill directory, or in any other way: a second copy of a skill with the same name ends up in conflict and does not load, and it no longer follows the version paperflow pins. The Kit provides:

| Skill | Used for |
| --- | --- |
| `paperflow` | Every change to the study: sources, hypotheses, questions, frozen rules, datasets, products, verdicts, the report |
| `exploratory-data-analysis`, `statistical-analysis`, `statistical-power` | Reading the derived tables, choosing tests, power before new data |
| `matplotlib`, `seaborn`, `scientific-visualization`, `academic-plotting` | Static figures built from product tables |
| `markdown-mermaid-writing` | Mermaid diagrams in Markdown |
| `scientific-writing`, `ml-paper-writing`, `systems-paper-writing`, `venue-templates` | Writing a paper from the finished study |
| `citation-management` | Finding and formatting citations; a citation is a study source only after `paperflow` registers it |
| `peer-review` | Reviewing a draft before it is shared |
| `humanizer` | Editing prose. This one is HagiCode's built-in skill (Core Skill Kit), not the paperflow copy |

The libraries the figure and statistics skills call are not installed on the machine either. Run them through `uv`, as the derive commands do, for example `uv run --no-project --with matplotlib --with seaborn python <script>`.

If one of them is missing from the session, check the declaration and the Kit instead of installing it:

```sh
hagi project-file validate --root .                # skillKits must list paperflow-org:paperflow
hagi skills base list                              # the paperflow base must be registered and show the name
hagi skills kit get --kit paperflow-org:paperflow  # base skills and their availability
```

On a machine where the paperflow repository is not yet a skill base, register it (`hagi skills base add`, see `hagi skills base --help`) instead of copying its skills. Change `skillKits` only with `hagi project-file set`, never by hand. A change of binding applies to sessions started afterwards. When a skill is missing from the kit itself, fix it in the paperflow repository (`pnpm skills:sync` after editing `skills/third-party/UPSTREAM.yaml`), not here.

## Layout

- `STUDY.yaml` - study name, title and the team file it points to.
- `hypotheses/H-00N.yaml`, `questions/Q-00N.yaml` - hypotheses and questions. Decision rules are frozen (`frozen_sha256`, `frozen_at`) before data is collected; do not change a frozen rule after seeing data. Add a new version instead.
- `sources/S-00N/source.yaml` - source descriptions and hashes. The audio itself is not stored here.
- `data/D-00N/` - datasets: `dataset.yaml`, `manifest.json`, `raw/` (inputs and Slurm job records) and `derived/` (tables built by `tools/`).
- `products/P-00N/` - `product.json` (envelope, written by hand, sealed by the CLI), `data.csv` (built by `tools/build_products.py` for P-001 to P-004 and by `tools/revision_products.py` for P-005 to P-015) and one `<chart-id>.svg` per declared chart (drawn by `tools/draw_charts.py`, recorded as `chart` outputs for a typeset paper). `products/products.yaml` lists them.
- `papers/<name>/` - papers written from this study (`PAPER.yaml`, with the study as `asr: ../..`). A paper reads the study and never changes it; see the paperflow `write-paper` skill.
- `posters/<name>/` - posters over this study (`POSTER.yaml`, with the study as `asr: ../..`). A poster reads the study and never changes it; see the paperflow `write-poster` skill. Check with `paperflow poster validate posters/<name>`.
- `presentation/report.yaml` and `presentation/text.md` - the report. Every number in the prose is a reference to a product cell (for example `P-001#1.0@wer`), not a typed value.
- `overview/` - generated (`README.md`, `graph.mmd`, `schedule.mmd`). Regenerate; do not hand-edit.
- `team/TEAM.yaml` - members with name, role and period only. No e-mail addresses or accounts.
- `tools/` - Python scripts. `tools/hpc/` holds the Slurm `.sbatch` files for the cluster.
- `.paperflow/` - registry written by the CLI; ignored by git.

## Checks

Run these after any change to the study:

```sh
paperflow validate              # add --no-registry to skip writing .paperflow/registry.json
paperflow verify                # recorded hashes; use --offline when external storage is not mounted
paperflow readme --out-dir overview --check
paperflow graph --format gantt --out overview/schedule.mmd --check
```

`--check` variants exit 1 when the generated file differs and write nothing.

## Rebuilding

- `python3 tools/build_products.py` - rebuilds `products/P-001` to `P-004` `data.csv` from the derived tables (standard library only), with the bootstrap intervals set by `rules/bootstrap-interval.yaml`. The intervals resample `derived/wer_blocks.csv` (errors per 200-word block, from `tools/wer_blocks.py`) and the timing repetitions.
- `uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/score.py` and `... tools/score_followup.py` - rebuild the derived tables of D-002, D-003, D-005, D-006 and D-007 from the raw runs. `tools/score_revision.py` (D-008 to D-010) and `tools/score_diag.py` (D-011 to D-014) are run the same way. Use the exact command in each `data/D-00N/dataset.yaml` (`derive.command`).
- `uv run --no-project --with transformers==5.19.0 --with jiwer==4.0.0 python tools/revision_products.py` - rebuilds `products/P-005` to `P-015` `data.csv` from the derived tables. Their intervals follow the rules named in `products/products.yaml`. Run it after the derived tables exist and before sealing.
- `uv run --no-project --with matplotlib==3.10.8 python tools/draw_charts.py` - redraws the `<chart-id>.svg` files of every product whose envelope declares `charts` (P-001 to P-010) from those declarations and `data.csv`. Run it after the build scripts and before sealing.
- `paperflow seal P-00N` - fills the hash fields of a product envelope after its files change.
- `paperflow readme --out-dir overview` and `paperflow graph --format gantt --out overview/schedule.mmd` - regenerate the overview (without `--check`, these write).

## Do not run without being asked

- `tools/run_asr.py`, `tools/asr_followup.py`, `tools/asr_revision.py`, `tools/asr_diag.py`, `tools/tempo_split.py` and `tools/hpc/*.sbatch` - recognition and timing runs on Northeastern's Explorer cluster (Slurm, GPU and CPU). They take hours, use GPUs and rewrite raw results. Do not run them from a local checkout.
- `tools/extract_aicr_baseline.py` - needs an external CSV path from another study.

## Conventions and traps

- Raw data under `data/*/raw/` is an input record. Do not edit it; if a run must be redone, add a new dataset.
- Hashes matter: after changing a product, its input tables or a rule, run `paperflow seal` and `paperflow verify`.
- Do not write a number into `presentation/text.md` by hand. Use a product cell reference.
- `README.md` contains a hand-written summary. The values of record are the products in `products/`; if they disagree, the products win and the README needs fixing.
- `.gitea/workflows/sync-main.yml` fast-forwards GitHub's `main` to this repository's `main` on every push and every 30 minutes. Do not force-push `main`; the workflow refuses to overwrite a diverged GitHub `main`.
- Commit subjects use conventional prefixes (`feat:`, `docs:`, `chore:`), as in the history.
- Do not commit audio files, `.paperflow/`, or anything that holds a secret or account detail.
