# ACT-Mem：冻结 MiniCPM 的全双工事务式长期记忆

## 1. 方法定位

ACT-Mem（Auditable and Causal Transactional Memory）是针对 DuplexLedger release 长会话 memory QA 的外置记忆模块。MiniCPM-o 4.5 的声学编码器、全双工 decoder、VAD、打断、流式调度和 TTS 权重全部冻结；可训练参数只属于 ACT-Mem controller/retriever/adapter。

核心假设是：全双工记忆不能把“ASR 听到的文本”直接等价为“公共记忆”。用户对旁人的话、backchannel、未完成片段、以及助手已经生成但尚未播放的语音，都可能造成 phantom memory。ACT-Mem 因此将记忆写入建模为带 `prepare/commit/abort/supersede` 的事务。

## 2. 总体架构

```text
用户音频 chunk
  -> MiniCPM frozen streaming_prefill / full-duplex generation
  -> frozen ASR/VAD event transcript（旁路）
  -> ACT-Mem Event Controller
       ├── addressee/speaker gate
       ├── semantic completeness
       ├── WRITE/UPDATE/IGNORE/RETAIN
       └── atomic entity-value proposal
  -> Transactional Ledger
       ├── active
       ├── superseded version chain
       ├── uncertain/aborted
       └── hot recurrent state
  -> QA type router + typed retriever
  -> compact evidence card
  -> MiniCPM QA-scoped native text prefill
  -> frozen MiniCPM speech answer
```

当前仓库实现首先提供可靠的 black-box/native text-prefill 版本：memory card 通过 `actmem_memory_context` 进入 MiniCPM 的 `streaming_prefill(text_list=...)`。未来可在同一协议上增加 KV snapshot/restore，使 memory text 只存在于单个 QA 的临时 scope。

## 3. 事务式事件记忆

### 3.1 状态

每个 slot 包含：

```json
{
  "entity_key": "review_time",
  "value": "this Saturday morning",
  "type": "schedule",
  "source_event_id": "e006",
  "event_index": 5,
  "confidence": 0.94,
  "status": "active",
  "supersedes": ["m01"],
  "audibility": "user_audible",
  "semantic_complete": true
}
```

`active` 是默认检索集合；`superseded` 只用于旧值错误和版本审计；`uncertain`/`aborted` 不参与普通 QA。容量超限时优先淘汰低置信、较旧且未被访问的 slot，不能删除 correction 链。

### 3.2 提交概率

对事件 `e_t`，controller 输出 operation、addressee、完整性和 confidence。提交概率定义为：

\[
p_{commit}=p(addressee=assistant) p(complete) p(WRITE/UPDATE) p(confidence).
\]

当 `p_commit >= tau_write` 才 commit；否则：旁聊和非 assistant 话语 abort，低置信事实进入 uncertain，pause/silence 只更新 hot state。

### 3.3 更正版本链

UPDATE 只允许同一 `entity_key`、新事件时间更晚且具有 correction 语义时 supersede 旧值：

```text
review_time:
  end of the month       -- superseded
  this Saturday morning  -- active
```

检索 latest-value 时只返回 active 新值；历史诊断仍保留旧值和 `superseded_by` provenance。

## 4. 查询路由与抗干扰检索

问题先路由为：

- `latest_value_qa`：只取目标 entity 当前 active value；
- `ordinary_memory_qa`：取 top-4 active facts；
- `final_summary_qa`：按 type/entity 聚合，最多 top-8；
- `distractor_ignore` 与 full-duplex behavior check：不检索 memory，避免将拒答题错误地变成事实 QA。

检索分数由 dense similarity、词法 overlap、recency、confidence 和 stale/distractor penalty 组成。训练 hard negatives 包括同 entity 的 superseded 值、相邻事件、side-talk 和跨 session 同名 entity。若问题证据不足，gate 返回空集合并回退原始 MiniCPM。

## 5. MiniCPM 接入

现有 MiniCPM runtime 确认提供 `streaming_prefill(audio_waveform=...)` 和 `streaming_prefill(text_list=...)`，但没有稳定公开的 hidden-state/KV API。因此当前实现准确称为：

> Frozen MiniCPM-o 4.5 + ACT-Mem controller + native text-prefill conditioning

QA 时序为：

1. stable-silence 后输入 QA audio；
2. `set_memory_context` 设置 ACT-Mem card；
3. worker 先 prefill QA audio，再 prefill 一次 memory text；
4. 沿用原生 `streaming_generate` 输出语音；
5. 记录 retrieved ids、gate、card、ASR transcript 和失败归因。

不在 context、interruption、backchannel 和 side-talk 阶段注入 memory。

## 6. 训练目标

### 阶段 A：Event Controller

```text
L_ledger = L_operation
          + 0.3 L_addressee
          + 0.3 L_complete
          + 0.2 L_confidence
          + 0.8 L_atomic_slot
          + 0.8 L_supersession
```

按 session chronological prefix 训练，使用 noisy transcript；gold transcript 仅用于诊断。必须覆盖 WRITE/UPDATE/IGNORE/RETAIN、旁聊、backchannel、pause 和两次 correction。

### 阶段 B：Retriever

```text
L_retrieval = InfoNCE
             + 0.5 hard-negative ranking
             + 0.5 superseded rejection
             + 0.5 distractor rejection
```

每个 QA 至少包含一个正例、同 entity 旧值、相邻 distractor 和跨 session hard negative。latest-value 的 margin 必须满足 `new > old`。

当前公开实现使用 native text-prefill 传递 evidence card；MiniCPM 的语音生成组件和权重保持冻结。

## 7. 数据、切分和防泄漏

使用 `${ACTMEM_DATA_ROOT}`：train 660 session、validation 175、calibration 40、heldout_test 219。session 是最小切分单位。`expected_memory_state`、`answer_target`、`supporting_memory_ids` 和 QA 之后事实只能作为 supervision，不能在线输入。最终 heldout 只运行一次，不参与阈值和 checkpoint 选择。

## 8. 必做消融

1. No-memory MiniCPM；
2. FIFO 最近事件；
3. 普通 text-RAG；
4. ACT-Mem 去掉 addressee gate；
5. ACT-Mem 去掉 supersession；
6. ACT-Mem 去掉 distractor penalty；
7. ACT-Mem native text-prefill；
8. oracle-state upper bound。

## 9. 论文主指标

主 memory 指标：Slot Accuracy、Latest-Value Accuracy、Updated-Value Accuracy、Superseded-Value Error、Distractor Adoption、Distractor Rejection、Evidence Recall@1/4、Answer Accuracy Given Response、response rate、token-F1、summary fact coverage。同步报告 AdaptiveFD、ESR、overlap/carry-in、stop latency、controller P95 latency 和显存。

以 session 为 bootstrap 单位，进行 paired bootstrap 95% CI；按 language、scenario、question type 和 context duration 分桶。normalized exact match 当前在多个模型上全为 0，必须并列报告并审计其归一化实现，不能单独作为结论。

