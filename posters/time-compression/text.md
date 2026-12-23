## tip

One practitioner reports that playing audio at two or three times speed before transcription saves time and cost with almost no loss of quality {{cite:asr:S-004}}. We tested accuracy and local processing time.

## expected

Each decision rule was frozen before its data. The accuracy limit is `+10%` relative word error rate (WER); the time targets are `30%` of total time, or `40%` of compression time.

## accuracy

At `1.25x` the rise is {{cell:asr:P-001#1.25@wer_rel_increase}}, but its interval ({{cell:asr:P-001#1.25@wer_rel_increase_low}} to {{cell:asr:P-001#1.25@wer_rel_increase_high}}) crosses the limit: undecided.

## time

Sequential decoding spends most of its time writing out words, and there are as many words as before. Four parallel segments save {{cell:asr:P-003#2.0|4@prep_saved}} of the compression step, below the target.

## close

For this model, changing the decoding method saves far more time than speeding up the audio.

## practice

- Chunked batched decoding of the original audio takes {{cell:asr:P-004#1.0@total_s}} s against {{cell:asr:P-004#1.0@total_s_sequential}} s for sequential decoding.
- It makes more word errors: {{cell:asr:P-004#1.0@wer}} against {{cell:asr:P-004#1.0@wer_sequential}}.
- With sequential decoding, from `1.5x` on the accuracy limit is exceeded and little time is saved.

## limits

One model, three recordings from one domain. Times are from one run per setting. The rules were moved to read intervals after the data was seen; the earlier rules gave the same verdicts. Later exploratory runs: the splitting result differs between nodes, and repeated rounds leave the chunked time test undecided.

## method

- Three U.S. Supreme Court oral arguments, scored against the official transcripts.
- Audio sped up with ffmpeg `atempo`, pitch kept, from `1.0x` to `3.0x`.
- Recognized by `whisper-large-v3-turbo` on one GPU, by sequential and by chunked batched decoding.
- Measured: word errors and total processing time.

## study

Every number and verdict on this sheet is read from the records of the study: `github.com/paperflow-org/paperflow-demo-asr-compressed-audio`
