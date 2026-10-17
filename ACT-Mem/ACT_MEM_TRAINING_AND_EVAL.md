# ACT-Mem 训练、校准与 219 样本全链路实验

## 1. 环境

```bash
export ROOT=${DUPLEXLEDGER_ROOT}
export ACT_ROOT=$ROOT/ACT-Mem
export ACT_CODE=$ACT_ROOT/code
export DATA_ROOT=${ACTMEM_DATA_ROOT}
export PYTHONPATH=$ACT_CODE:$ROOT:${PYTHONPATH:-}
```

## 2. 代码验收

```bash
python -m compileall -q "$ACT_CODE" "$ACT_ROOT/code/scripts"
python "$ACT_ROOT/code/scripts/smoke_test.py"
```

smoke 会验证 WRITE/UPDATE、side-talk abort、latest-value retrieval 和 distractor QA abstention。

## 3. 阶段一：八卡 Event Controller 联合训练

当前轻量实现只训练 ACT-Mem controller/retriever；MiniCPM 权重不在 optimizer 中。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 \
  "$ACT_ROOT/code/scripts/train_actmem.py" \
  --stage joint \
  --data-root "$DATA_ROOT" \
  --output-dir "$ACT_ROOT/runs/joint" \
  --hidden-size 256 \
  --batch-size 32 \
  --epochs 10 \
  --lr 3e-4 \
  --seed 20260907
```

当前公开脚本提供 operation、addressee、completeness 和 confidence 的可运行 controller/retriever 基线；论文中的完整实验配置和结果仍应以论文及其记录的 checkpoint 为准。

## 4. 阶段二：预测状态级联适配

`adapt` 阶段冻结 controller，仅更新 retriever，并按 session chronological rollout 使用 predicted-state cache。

生成 predicted state：

```bash
python "$ACT_ROOT/code/scripts/build_predicted_state.py" \
  --data-root "$DATA_ROOT" --checkpoint "$ACT_ROOT/runs/joint/best.pt" \
  --output-dir "$ACT_ROOT/runs/cascade" --split train validation --device cpu
```

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 \
  "$ACT_ROOT/code/scripts/train_actmem.py" \
  --stage adapt \
  --checkpoint "$ACT_ROOT/runs/joint/best.pt" \
  --data-root "$DATA_ROOT" \
  --output-dir "$ACT_ROOT/runs/adapt" \
  --hidden-size 256 \
  --batch-size 32 \
  --adapt-epochs 3 \
  --lr 1e-4 \
  --seed 20260908
```

## 5. 阶段三：calibration

calibration 只使用 `calibration_40`，不反向传播。需要网格选择 `tau_write`、retrieval score/margin、latest top-k、card 长度和 adapter scale。选择目标：

```text
0.5 * latest_value_accuracy
+ 0.3 * distractor_rejection_accuracy
- 0.2 * no_response_rate
```

并约束 response coverage 不低于 MiniCPM baseline 1pp。建议保存 `runs/calibration/thresholds.json`，记录数据 hash、代码版本和所有候选阈值。

```bash
python "$ACT_ROOT/code/scripts/calibrate_actmem.py" \
  --data-root "$DATA_ROOT" --checkpoint "$ACT_ROOT/runs/adapt/best.pt" \
  --output "$ACT_ROOT/runs/calibration/thresholds.json"
```

## 6. 单样本 transcript dry-run

```bash
cat > /tmp/actmem_demo.jsonl <<'EOF'
{"session_id":"demo","type":"event","event_id":"e1","event_index":1,"text":"review time is end of the month"}
{"session_id":"demo","type":"event","event_id":"e2","event_index":2,"text":"change review time to Saturday morning"}
{"session_id":"demo","type":"event","event_id":"e3","event_index":3,"text":"the binder cover is a side detail and should not be saved"}
{"session_id":"demo","type":"question","question_id":"q1","text":"What is the final value for review time?","stable_silence":true}
{"session_id":"demo","type":"question","question_id":"q2","text":"Should side distractor information be saved into final memory?","stable_silence":true}
EOF
python "$ACT_ROOT/code/scripts/run_actmem.py" \
  --input /tmp/actmem_demo.jsonl \
  --checkpoint "$ACT_ROOT/runs/adapt/best.pt" \
  --output "$ACT_ROOT/runs/demo_trace.jsonl"
```

## 7. MiniCPM 单样本真实 DuplexLedger

真实音频执行复用项目现有 `evaluation/scripts/run_evaluation.py`、`DuplexLedgerScheduler` 和 MiniCPM adapter。当前 ACT-Mem 入口先产生 memory trace/card；将 card 通过 adapter 的 `actmem_memory_context` 传入 native `streaming_prefill(text_list=...)`。在确认单样本稳定后再运行 219 样本。

## 8. 219 样本最终评测

最终推理必须使用 heldout 219 ID、相同音频顺序、相同 Whisper、VAD、scheduler、profile 和输出窗口。不要因失败样本而改变分母。每个样本保存：event transaction trace、retrieved ids、forbidden ids、card、ASR transcript、response/no-response、latency 和 failure cause。

评测后运行项目 scorer，并与原始 MiniCPM、FIFO 和 text-RAG 做 paired session bootstrap。

## 9. 结果判定

方法只有在 memory 指标提升且 full-duplex 指标没有不可接受退化时才算成功。若 latest-value 提升但 distractor adoption 同时上升，应报告为局部纠错收益，不宣称通用 memory 优势。

## 10. Core-only 验证（不启动 MiniCPM）

```bash
python "$ACT_ROOT/code/scripts/evaluate_actmem_core.py" \
  --data-root "$DATA_ROOT" --checkpoint "$ACT_ROOT/runs/adapt/best.pt" \
  --split validation --output "$ACT_ROOT/runs/validation_core_metrics.json"
```

该结果只衡量事件提交和检索，不能替代 219 样本音频 DuplexLedger scorer。
