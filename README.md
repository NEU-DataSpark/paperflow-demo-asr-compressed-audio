# Research ASR for compressed audio

A study built with [Paperflow](https://github.com/paperflow-org/paperflow). It asks whether time-compressing audio (playing it back faster with the pitch kept) before automatic speech recognition (ASR) saves enough time to be worth the loss in accuracy.

The repository root is the root of the study. The study structure follows the Paperflow layout, as in [paperflow-demo](https://github.com/paperflow-org/paperflow-demo).

## Setup

- Model: `openai/whisper-large-v3-turbo` at a fixed revision, fp16, greedy decoding, English.
- Test set: three U.S. Supreme Court oral arguments (dockets 23-1345, 23-146 and 23-824, about 2.65 hours, 30,369 reference words), scored against the official transcripts with the Whisper English text normalizer.
- Time compression: ffmpeg `atempo`, from 1.0x to 3.0x.
- Compute: Northeastern's Explorer cluster (Slurm). Recognition ran on one NVIDIA L40S and the ffmpeg timing on CPU nodes. Each dataset keeps its job record (sacct, GPU samples, environment, pip freeze) under `data/D-00N/raw/job/`.

## Results

Each hypothesis had a decision rule that was frozen before its data was collected. On 2026-12-22 the rules were moved to version 2, which reads the bounds of a 95% bootstrap interval (`rules/bootstrap-interval.yaml`: 200-word blocks within each recording, resampled 10,000 times) instead of the point estimate. Version 2 was frozen after the data was seen, so `paperflow validate` reports it as `W-RULE-LATE`; version 1 gave the same verdicts. All three are refuted:

| Hypothesis | Claim | What the data showed |
| --- | --- | --- |
| H-001 | With sequential decoding, WER stays within +10% relative up to 2.0x, and 2.0x saves at least 30% of the total time | WER rises 19.4% at 1.5x (interval 15.6% to 23.6%) and 70.0% at 2.0x (60.9% to 80.8%), and 2.0x saves only 6.0% of the time (one run, no interval). At 1.25x the interval (5.9% to 12.7%) crosses the +10% limit, so that speed is undecided |
| H-002 | Splitting the audio into 4 segments processed in parallel saves at least 40% of the ffmpeg time at 2.0x without changing WER | It saves 33.6% (interval 17.6% to 39.7%, entirely below 40%). The WER change is -0.24 points, but its interval (-0.65 to +0.11) reaches below -0.5, so the WER question is undecided. 8 segments save 46.5% (33.4% to 49.6%; an observation outside the rule) |
| H-003 | With chunked batched decoding, 2.0x saves at least 30% of the total time | It saves 25.2% (one run, no interval). Chunked decoding alone is about twice as fast as sequential decoding, but its WER at 1.0x is higher (8.1% against 5.2%) |

The report is in [`presentation/`](presentation/): `report.yaml` holds the sections and `text.md` the prose. Every number in the prose is a reference to a product cell. The generated overview of all objects is in [`overview/README.md`](overview/README.md), with the full graph in `overview/graph.mmd`. To read the study in a browser, run `docker compose up -d --build` and open http://localhost:8081 (see `docker-compose.yml`), or run `paperflow viewer`.

This table is a hand-written summary. The values of record are the products in `products/`.

A poster over the study is in [`posters/time-compression/`](posters/time-compression/): one 36 × 24 in sheet with the three recorded verdicts, numbers read from product cells and charts of the products. It reads the study as `asr` without changing it. Parts that show exploratory products are labelled as such. No snapshot is kept yet, so Paperflow Viewer marks the sheet as a draft; `paperflow viewer` lists it under Posters.

Datasets D-008 to D-014 and products P-005 to P-015 were added for the revisions of the paper in [`papers/`](papers/) and came after these verdicts. They are exploratory: they answer no question and test no hypothesis, so they do not change the table above.

## What is new

Three innovations are recorded in [`innovations/`](innovations/) with the searches of existing work and the closest works. On 2026-12-24, after the verdicts, `kun-yu` judged each as not done, so they are established. The searches came after the research: they do not show that existing work was surveyed before it started. The paper states these three contributions in its Contribution section (`papers/time-compression/text.md`).

| Innovation | Proposed contribution | Closest work found |
| --- | --- | --- |
| I-001 (H-001) | Total processing time of time-compressed long recordings, together with WER per factor and its interval | WER against speed is already measured, also with bootstrap intervals on short utterances (S-017) and in a robustness benchmark (S-018); none of the works found measures the processing time |
| I-002 (H-002) | Time saved and WER change when segments change tempo in parallel and are joined | Parallel splitting and joining exists for transcoding (S-021) and transcription (S-020), without a tempo change |
| I-003 (H-003) | Time saved and WER change from time compression under chunked batched decoding | whisper.cpp once sped up audio 2x to save encoder work, sequentially and without measurements (S-019); WhisperX (S-016) batches without changing the tempo |

Two rounds of search found no work that covers any of the three as stated. This is not proof that none exists: OpenAlex and DBLP could not be used, the arXiv and Semantic Scholar APIs refused many queries, and citations were followed only for some of the closest works.

## Rebuilding

- `tools/score.py`, `tools/score_followup.py`, `tools/score_revision.py` and `tools/score_diag.py` rebuild the derived dataset tables from the raw transcripts. The exact command is the `derive.command` of each derived dataset (`data/D-00N/dataset.yaml`).
- `python3 tools/build_products.py` rebuilds products P-001 to P-004, including the bootstrap intervals; it reads its settings from `rules/bootstrap-interval.yaml` and the per-block error counts (`data/D-00N/derived/wer_blocks.csv`, written by `tools/wer_blocks.py`). `tools/revision_products.py` rebuilds the exploratory products P-005 to P-015. `paperflow seal P-00N` fills in their hashes.
- `paperflow validate` and `paperflow readme --out-dir overview --check` check the study. `paperflow graph --format gantt --out overview/schedule.mmd --check` checks the schedule chart.

## Team and schedule

The team is in [`team/TEAM.yaml`](team/TEAM.yaml) and is named by `team:` in `STUDY.yaml`. It has one member, Kun Yu (`kun-yu`): name, role and period only. Every actor recorded in this study is him: `kun-yu` drafted, verified the sources, froze the rules, collected the data, built the products, judged the verdicts and wrote the report on 2026-12-21, and on 2026-12-22 refroze the rules as version 2, rebuilt the products with intervals, judged again and revised the report. Every stage is therefore finished and there is no `PLAN.yaml`: a plan is only needed for stages that are still open. `paperflow team` lists the members, `paperflow schedule` shows who finished each stage and when, and [`overview/schedule.mmd`](overview/schedule.mmd) is the same schedule as a Mermaid gantt chart.

The audio files are not stored here. Their sources and SHA-256 hashes are recorded in `sources/` and in `data/D-001/raw/`.

## License

This project is licensed under the [Apache License 2.0](./LICENSE). Copyright belongs to NEU DataSpark; see [NOTICE](./NOTICE).
