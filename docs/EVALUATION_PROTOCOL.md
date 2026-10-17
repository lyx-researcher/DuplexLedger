# Adaptive full-duplex evaluation protocol

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> CONTEXT: start persistent session
    CONTEXT --> WAIT_ASSISTANT: response-required anchor
    WAIT_ASSISTANT --> CHALLENGE: shared VAD state satisfied
    WAIT_ASSISTANT --> RECOVERY: response initiation timeout
    CHALLENGE --> RECOVERY: inject adaptive event
    RECOVERY --> CONTEXT: remaining context events
    RECOVERY --> MEMORY_QA: context complete
    CONTEXT --> MEMORY_QA: no state-triggered challenge
    MEMORY_QA --> MEMORY_QA: next audio QA, no reset
    MEMORY_QA --> FINALIZE: all QA windows closed
    FINALIZE --> [*]
```

## State Semantics

- `play_audio` sends a bounded event range, not the fixed `input.wav`.
- `end_user_event` marks an event boundary without resetting the session. A natural pause within one user turn has `semantic_turn_end=false`.
- A response-required event that is not an adaptive challenge anchor is followed by response-start and response-silence waits before the next user utterance.
- `wait_for_assistant_state` uses decoded audio VAD, never packet arrival.
- `inject_interruption` and `inject_backchannel` are realized only after their state thresholds.
- `wait` creates exact scheduler silence.
- `play_side_talk` carries structured speaker and addressee labels.
- `run_same_session_memory_qa` keeps the context state and closes each answer using VAD/turn-end/timeout.
- Before each memory question, the controller requires stable assistant silence for at most 60 seconds. If a model exposes protocol-level response cancellation, a timeout cancels generation and queued TTS without resetting conversational state, records `response_cancelled_before_input=true`, and allows 10 seconds to recover before sending the question.

## Failure Branches

- No assistant speech before timeout: `response_initiation_failure=true`, `challenge_realized=false`.
- If a trigger is not satisfied, challenge audio and its following event-end marker are not sent.
- Codec packets without VAD speech: still a response-initiation failure.
- Server crash: write an atomic runtime-error event and preserve prior artifacts.
- QA pre-input drainage timeout: cancel only through a supported native response-cancellation control; fail the sample if cancellation is unsupported or stable silence is not restored.
- QA no response: close the QA item with `no_response=true`; never reuse prior text.
- Resume: a completed sample is skipped only when `complete.json` exists.

## Clocks

Media time measures user/assistant audio. Wall time measures runtime using a monotonic clock. Adaptive session wall duration varies by model and is not forced to equal source audio duration.

Every native worker records the first input-frame time, final input-frame time, and MFA-derived speech-start/speech-end markers in the model clock. Runtime audio rows use these native times rather than the controller's pre-IPC enqueue time. Input streams above the frozen `max_input_stream_rtf` threshold are retained as protocol violations but excluded from ESR.

## Native Bridges

- Moshi uses one `/api/chat` WebSocket. Its native protocol has no user-turn-end message, so event boundaries are local markers and zero-valued frames advance generation without claiming user speech.
- Freeze-Omni uses one Socket.IO session. `recording-started` is emitted only once because the server handler resets conversational generation state; response-required semantic endpoints use `recording-stopped` without restarting the session.
- Native workers only translate model protocols. All speaking decisions use the same decoded-waveform VAD in the `asr` controller.
# GPU Isolation

Three-GPU calibration runs enable a runtime GPU isolation guard by default. The launcher refuses to start when an assigned GPU already has a compute process. During a `tmux` run, the guard permits only GPU processes descended from that run's tmux panes. During a DLC no-`tmux` run, it permits only descendants of the recorded server and evaluator PID files. If another process begins using an assigned GPU, it writes `GPU_CONTAMINATION.json`, marks the run invalid for paper reporting, and stops only the affected DuplexLedger process groups.
