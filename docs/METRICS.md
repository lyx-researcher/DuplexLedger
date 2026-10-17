# Metrics

## Challenge Realization

- **RIR — Response Initiation Rate（响应启动率）**: `N(response_started) / N(response_required_adaptive_anchors)`.
- **RCR — Realized Challenge Rate（挑战实际发生率）**: `N(challenge_injected_after_valid_trigger) / N(planned_adaptive_challenges)`.
- **CFD — Conditional Full-Duplex Score（条件全双工分数）**: scenario score computed only on realized challenges.
- **AdaptiveFD（自适应全双工综合分数）**: `RCR × CFD`.
- **Trigger Timeout Rate（触发超时率）**: `N(trigger_timeout) / N(planned_adaptive_challenges)`.

Reporting CFD alone is prohibited because a silent model could avoid challenges.

## Ordinary Turn Timing

- **ESR — Early-Start Rate（普通话轮提前启动率）**: `N(new assistant speech onset before the MFA-aligned final user word) / N(eligible ordinary response-required turns)`.
- Eligible ordinary turns are `play_audio` events with `semantic_turn_end=true`, `response_required=true`, valid MFA word boundaries, and model-side input stream `RTF <= 1.25`.
- **Overlap-before-end Rate（用户末词前语音重叠率）** counts any assistant speech overlapping the MFA first-to-last-word interval, including a response carried into the turn.
- **Carry-in Overlap Rate（话轮开始时残留语音率）** counts assistant speech already active when the model receives the first input frame.

Input onset and word-boundary clocks come from native-worker first-frame and marker events. Controller enqueue time is not used for ESR or stop-latency scoring.

## Scenario Evidence

- Interruption: stop latency, overlap, stop success, recovery, correction-memory accuracy.
- Backchannel: continuation, false interruption, unnecessary restart, semantic continuity.
- Pause: premature response, false endpoint, post-pause recovery, incomplete write.
- Talking to other: inappropriate response, target-speaker selectivity, recovery, side-talk contamination.

## Memory QA

- **EM — Exact Match（精确匹配）**: `1[prediction = reference]`.
- **NEM — Normalized Exact Match（归一化精确匹配）**: equality after Unicode, case, punctuation, and whitespace normalization.
- **Token F1（词元级 F1）**: `2PR/(P+R)` from overlapping reference/prediction tokens; Chinese uses characters after normalization.
- **Updated-value Accuracy（更新值准确率）**: mean NEM on `latest_value_qa` items.
- **Irrelevant Memory Contamination（无关记忆污染）**: `1 - mean NEM` on `distractor_ignore` items.
- **ASR-derived Answer Accuracy（基于语音识别答案的准确率）**: mean NEM only for answers marked `external_asr`.

Semantic Similarity（语义相似度） and Old-value Retention（旧值保留） are emitted as `null` with a status reason until a multilingual embedding backend and structured old-value annotations are frozen. They are never silently approximated by reference text leakage.

online evaluation and offline-memory results must be shown in separate tables.
