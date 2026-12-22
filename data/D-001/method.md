# D-001 Collection protocol

Status: collected on 2026-12-21 (Slurm job 12780341), after the decision rule of H-001 was frozen at version 1.

## Changes made before collection

- Hardware: planned on the local RTX 4060 Laptop GPU; moved, at the owner's request and before any recording was
  transcribed, to one NVIDIA L40S of the Northeastern Explorer cluster so that the run follows the cluster's job
  rules and its time, CPU and environment are recorded. The decision rule does not name the hardware, so it is unchanged.
- Environment: the first attempt borrowed the existing `aicr-asr-research` environment on the cluster; it could not
  import `transformers` (job 12780078, nothing recorded). The study then built its own environment from
  `tools/hpc/requirements.txt` with the same top-level versions as that project's cu128 run.

## Material

- Recordings: three U.S. Supreme Court oral arguments, chosen as the three with the shortest official transcripts in the 20-hearing SCOTUS test set of the team's `aicr-asr-research` project (a demo-sized sample, not a representative one):

  | Source | Case | Docket | Argued |
  | --- | --- | --- | --- |
  | S-010 | Rivers v. Guerrero | 23-1345 | 2025-03-31 |
  | S-011 | Connelly v. United States | 23-146 | 2024-03-27 |
  | S-012 | United States v. Miller | 23-824 | 2024-12-02 |

  The audio is the official MP3 on supremecourt.gov (the url of each source); it is downloaded at collection time and not stored in this repository. `raw/audio.sha256` holds the SHA-256 of each downloaded file and `raw/job/env-12780341.json` its duration.
- References: the official argument transcripts (Heritage Reporting Corporation, linked in each source's `csl.note`), turned into plain text with speaker labels, stage directions, page headers and line numbers removed, using the same cleaning as `aicr_pipeline/scotus.py` in `aicr-asr-research`. The cleaned text was taken from the `reference_transcript` column of the `aicr-asr-research` file `outputs/site-data/results/scotus_test20_all/stage1_transcripts.csv` (sha256 `e784f181…d304`, the same file as D-004) and stored as `raw/ref/<docket>.txt`. The transcripts are close to verbatim but not a strict verbatim record (some disfluencies and false starts are omitted), so absolute WER includes this mismatch; the relative increase over 1.0x cancels most of it.
- Model: `openai/whisper-large-v3-turbo` (S-002) at revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`, loaded once through Hugging Face Transformers 5.19.0. The model's `normalizer.json`, `config.json`, `generation_config.json` and `preprocessor_config.json` are copied into `raw/model/`; the weight file's SHA-256 is in `raw/job/env-12780341.json`.
- Hardware: one NVIDIA L40S (46 GB, driver 570.86.15) and 8 cores of an Intel Xeon Gold 6442Y with 32 GB RAM, Slurm partition `sharing`, node `d4051`, fp16. All 21 runs ran in this one job, so every speed factor shares the same GPU, CPU and software.

## Procedure

1. For every recording and every speed factor in {1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0}, make a time-compressed copy of the whole recording with ffmpeg `atempo` (S-009), which keeps the pitch. Factors above 2.0 are built by chaining two `atempo` instances of the square root of the factor, because a single instance above 2 skips samples. Output: 16 kHz mono WAV.
2. Transcribe each copy as long-form audio (sequential 30-second windows, as Whisper does for audio longer than 30 seconds) with language set to English, task `transcribe`, greedy decoding (temperature 0), no timestamps in the output.
3. Time the tempo change and the transcription of each recording separately with a monotonic clock, after a warm-up on a short clip that is not recorded, with the model already loaded.
4. Record one row per recording and speed factor in `raw/runs.csv`: docket, speed factor, original duration (s), compressed duration (s), tempo-change time (`prep_s`: ffmpeg decode, `atempo` and resample; the 1.0x copy goes through the same conversion without `atempo`), WAV read time (`load_s`), recognition time (`asr_s`), their sum (`total_s`), and the GPU peak memory; the hypothesis text goes into `raw/hyp/<docket>_<speed>.txt`.

Runs were made in a fixed order (recording by recording, speed factors ascending), once each; there are no repeats, so the timings carry run-to-run noise that is not measured.

## Job record

`raw/job/` keeps what the cluster reported for job 12780341:

| File | Content |
| --- | --- |
| `env-12780341.json` | host, CPU model and usable cores, node memory, GPU (`nvidia-smi`), Slurm variables, Python and package versions, CUDA and cuDNN, ffmpeg version, model revision and weight hash, script hash, decoding settings, model load and warm-up time, start and end |
| `sacct-12780341.txt` | Slurm accounting: allocation (8 CPUs, 1 GPU, 32 GB), submit, start, end, elapsed 00:12:27, total CPU time 13:47.8, MaxRSS 2.57 GB, `COMPLETED 0:0` |
| `run-report-12780341.csv` | the hpc-operator run report: 19 samples while running (CPU, memory, GPU utilization and memory) and the closing row from `sacct` |
| `gpu-12780341.csv` | `nvidia-smi` every 10 s: time, GPU utilization (%), memory used (MiB), power (W), temperature (C). Mean utilization 42%, peak 56%, peak memory 2.5 GB |
| `pip-freeze-12780341.txt` | every installed Python package |
| `slurm-12780341.log` | the job log |

The cluster username in two paths of `env-12780341.json` is replaced by `$HPC_ROOT`.

## Derived datasets

- D-002 (WER by speed factor): references and hypotheses normalized with the Whisper English text normalizer (S-001), WER pooled over the three recordings (total errors divided by total reference words) per speed factor, per-recording WER, and the relative increase over 1.0x.
- D-003 (recognition time by speed factor): total tempo-change and recognition seconds per speed factor, real-time factor against the original duration, and the fraction of time saved relative to 1.0x.

Scripts: `tools/run_asr.py`, `tools/hpc/` (collection) and `tools/score.py` (D-002, D-003).
