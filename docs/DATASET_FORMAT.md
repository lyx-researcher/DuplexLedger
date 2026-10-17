# Dataset Format

Each sample contains immutable links to `input.wav`, `source.json`, `timestamp.json`, `memory_qa.json`, and `reference_behavior.json`, plus release-owned evaluation metadata.

```text
data/{language}/{scenario}/{dialogue_id}/
├── input.wav
├── events/{event_id}_{speaker}.wav
├── qa_audio/{question_id}.wav
├── source.json
├── timestamp.json
├── memory_qa.json
├── reference_behavior.json
├── actual_event_windows.json
├── interactive_manifest.json
└── eval_manifest.json
```

`actual_event_windows.json` stores source hashes, MFA first/last word boundaries, playback sample ranges, residual silence, optional VAD boundaries, and QC flags. Source files are never trimmed in place.

`interactive_manifest.json` is the evaluation execution source. All audio paths in it are relative to the repository root. `input.wav` is compatibility-only.
