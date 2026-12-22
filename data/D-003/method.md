# D-003 Derivation protocol

Derived from D-001 (`raw/runs.csv`) with `tools/score.py` (command in `dataset.yaml`, `derive.command`).

- Per run: `total_s` = `prep_s` (ffmpeg decode, tempo change and resample to a 16 kHz WAV) + `load_s` (reading the
  WAV) + `asr_s` (recognition with the model already loaded and warmed up, CUDA-synchronized), all measured in one
  Slurm job on one NVIDIA L40S (job 12780341; hardware and software in `D-001/raw/job/`).
- Per speed factor: each time column summed over the three recordings; `rtf_orig` = total / original audio
  duration; `time_saved` = 1 - total at that speed / total at 1.0x (`derived/time_by_speed.csv`).
- Model load (1.2 s) and warm-up (2.3 s) are paid once per job and are not part of any run.

Each run was made once, in a fixed order (recording by recording, speed factors ascending), so run-to-run timing
noise is not measured.
