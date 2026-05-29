# Recursive Self-Improving Vision-Language Models: A Unified Framework

## Core Idea

A closed-loop system where a VLM acts as both student and judge: it evaluates data quality, proposes training configurations, trains itself, re-evaluates, and iterates — with no human in the loop. The convergence criterion is the VLM's own approval of its outputs.

```
┌─────────────────────────────────────────────────────────────┐
│                   RECURSIVE VLM LOOP                        │
│                                                             │
│  Raw Data Pool                                              │
│       │                                                     │
│       ▼                                                     │
│  [VLM Judge] ──── scores / filters / curates data          │
│       │                                                     │
│       ▼                                                     │
│  Preference Dataset (chosen / rejected pairs)               │
│       │                                                     │
│  [VLM Agent] ──── proposes hyperparameters                  │
│       │                                                     │
│       ▼                                                     │
│  Training Run (DPO / RLHF / SFT)                           │
│       │                                                     │
│       ▼                                                     │
│  Updated VLM weights                                        │
│       │                                                     │
│       └──────────────────────────────────────────────────►  │
│                      [VLM Self-Evaluates]                   │
│                      approve? → stop / continue loop        │
└─────────────────────────────────────────────────────────────┘
```

---

## Component 1: RLAIF and Multimodal RLAIF

**What it is:** Reinforcement learning from AI feedback — an AI model provides reward/preference labels instead of human annotators.

**Key paper:** VLM-RLAIF (ACL 2024) — applies this to video-text alignment: a multimodal model generates self-preference feedback to score video-caption pairs, then trains the video model on that signal.

**Role in the framework:**
- Replaces the human reward model entirely
- The VLM judge scores (image, text) pairs on dimensions like faithfulness, helpfulness, hallucination
- Generates `(prompt, chosen_response, rejected_response)` triples automatically
- Scales labeling to arbitrary dataset size at near-zero marginal cost

**Open problem:** AI feedback inherits the judge's biases — if the judge is miscalibrated, the student learns to satisfy a flawed reward rather than genuine quality. This motivates the calibration work in Component 3.

---

## Component 2: Self-Rewarding Language Models

**What it is:** Meta's Self-Rewarding Language Models (2024) — the same model generates candidate answers, judges them via LLM-as-a-Judge prompting, creates preference data, and re-trains with iterative DPO. Repeated over multiple rounds (M1 → M2 → M3).

**Key mechanism:**
1. Model generates N candidate responses to a prompt
2. Same model scores each response using a judge prompt ("On a scale of 1–5, evaluate this response...")
3. Best / worst responses form DPO preference pairs
4. Fine-tune → new model → repeat

**Role in the framework:**
- Establishes the core iterative DPO loop that your system extends to vision
- Shows that self-generated preference data can compound: M3 > M2 > M1 on instruction following
- Critical baseline: your VLM system should be compared against this text-only version to isolate the value of multimodal self-reward

**Gap this work leaves:** Text-only. No vision. No hyperparameter optimization. No data curation beyond pair selection.

---

## Component 3: Self-Rewarding VLMs / Calibrated Feedback

**What it is:** Calibrated Self-Rewarding Vision Language Models — extends the self-rewarding loop to VLMs, adding visual constraints to the judge step to reduce hallucination in preference data.

**Key mechanism:**
1. VLM generates candidate responses to (image, question) pairs
2. VLM evaluates candidates with explicit visual grounding — judge must cite visual evidence
3. Calibration step: normalizes scores across candidates to reduce positional/verbosity bias
4. Preference pairs fed into DPO; iterates

**Role in the framework:**
- This is the closest prior work to your proposal
- The calibration step is crucial: without it, the judge's biases contaminate every training round and errors compound
- Your system should build on or extend this calibration — e.g., ensemble multiple judge prompts, use visual attention maps to verify grounding claims

**What your framework adds:**
- Calibrated Self-Rewarding VLMs fixes the judge prompt but holds hyperparameters constant
- Your loop closes over hyperparameters too (see Component 5)
- Your loop also includes data curation at the pool level, not just pair selection

---

## Component 4: VLM-as-a-Judge — Capabilities and Failure Modes

**What it is:** MLLM-as-a-Judge (2024) — systematic benchmark of whether multimodal models can reliably score, rank, and compare multimodal outputs.

**Findings:**
- VLM judges can perform scoring, pairwise comparison, and ranking
- But they exhibit: position bias (prefer first-listed response), verbosity bias, hallucination about image content in the judgment, and inconsistency across equivalent phrasings
- Agreement with human preferences is still well below inter-annotator human agreement

**Role in the framework:**
- This is the core limitation section of your paper
- Every loop iteration inherits these biases; they can accumulate
- Motivates mitigation strategies that must be built into the judge step:
  - **Calibration:** normalize scores, shuffle candidate order
  - **Multi-judge ensembling:** run judge from multiple prompts / temperatures, take majority
  - **Visual grounding verification:** require judge to produce bounding box or region citation before scoring
  - **Human spot-checking:** periodic human audit of judge decisions to detect drift

**Threat to your framework:** If the judge is systematically wrong in a direction, the loop converges to a locally judged-good but actually bad model. This must be addressed empirically (show judge-human correlation holds across rounds) and architecturally (calibration, grounding constraints).

---

## Component 5: LLM/VLM Agent for Hyperparameter Optimization

**What it is:** AgentHPO and related work — an LLM agent observes experiment results (loss curves, eval metrics, benchmark scores) and proposes the next hyperparameter configuration, replacing traditional HPO methods (grid search, Bayesian optimization, etc.).

**Key mechanism:**
1. Agent receives: model description, dataset description, previous runs and their metrics
2. Agent proposes next config: learning rate, batch size, DPO β, number of iterations, data mixture ratios
3. Run experiment → feed results back to agent
4. Agent reasons about what changed and why, proposes next step

**Role in the framework:**
- Closes the loop at the training configuration level, not just the data level
- The VLM itself (or a separate LLM agent) can inspect its own eval metrics and adjust
- In a fully autonomous system: the judge VLM evaluates output quality → agent reads that signal → agent proposes new hyperparameters → re-train → repeat

**What this enables:**
- Adaptive β in DPO: tighten/loosen KL penalty based on whether the model is collapsing or not moving
- Adaptive data mixing: if the judge flags hallucination on spatial reasoning, increase the proportion of spatial QA pairs
- Early stopping: agent decides when additional iterations yield diminishing returns

---

## Component 6: Self-Improving VLM Judges Without Human Annotations

**What it is:** A 2025/2026 paper — trains a VLM judge using only self-synthesized multimodal data, reasoning traces, and iterative filtering. Improves judge accuracy on VL-RewardBench without any human-labeled preference data.

**Key mechanism:**
1. VLM generates (image, question, response_A, response_B) judgment tasks
2. VLM generates chain-of-thought reasoning for which response is better
3. Iterative filtering: only keep judgments where reasoning is internally consistent (the conclusion follows from the stated reasoning)
4. Fine-tune the judge on these self-filtered examples → better judge → iterate

**Role in the framework:**
- Addresses the core failure mode from Component 4: the judge itself improves in lock-step with the student
- Without this, the judge is static and eventually the student "saturates" the judge's discrimination ability
- With this, as the student improves, the judge is also re-trained to be a stricter and more accurate evaluator
- Creates a co-evolutionary dynamic: student and judge both improve each round

**Integration:** In your framework, each outer loop iteration should include:
1. Student training step (DPO on judge-curated data)
2. Judge training step (self-synthesized judgment data + iterative filtering)
3. Hyperparameter update step (agent reads metrics, proposes next config)
4. Convergence check (judge evaluates student on held-out eval set; stop if delta < threshold)

---

## Unified Framework: Recursive VLM Self-Improvement

### Full Algorithm

```
Initialize:
  VLM_student = pretrained VLM (e.g., LLaVA, InternVL, Qwen-VL)
  VLM_judge = same or separate VLM
  Data_pool = large unlabeled (image, prompt) dataset
  Agent = LLM agent with experiment history buffer
  Config = initial hyperparameters {lr, batch_size, β, n_epochs, data_mix}

Loop (round t = 1, 2, 3, ...):

  1. DATA CURATION (RLAIF / Calibrated Self-Rewarding VLM)
     - VLM_judge scores each (image, prompt, response) triple in Data_pool
     - Apply calibration: shuffle order, normalize scores, require visual grounding citation
     - Select top-k as "chosen", bottom-k as "rejected"
     - Form preference dataset D_t

  2. TRAINING (Self-Rewarding DPO)
     - Train VLM_student on D_t using DPO with Config_t
     - Log: loss curve, KL divergence from reference, eval benchmark scores

  3. JUDGE IMPROVEMENT (Self-Improving VLM Judge)
     - VLM_judge generates new judgment tasks from D_t responses
     - Generate chain-of-thought reasoning traces
     - Filter: keep only internally consistent reasoning
     - Fine-tune VLM_judge on filtered data → VLM_judge_{t+1}

  4. HYPERPARAMETER UPDATE (AgentHPO)
     - Agent receives: metrics from step 2, judge calibration stats from step 3
     - Agent proposes Config_{t+1}: adjust lr, β, data mix ratios, etc.
     - Record reasoning in experiment history

  5. CONVERGENCE CHECK
     - VLM_judge_{t+1} evaluates VLM_student on held-out eval set
     - Compute delta = eval_score_t - eval_score_{t-1}
     - If delta < ε for k consecutive rounds: stop
     - Also check: judge-human agreement on eval subset (detect drift)

Output: VLM_student_T, VLM_judge_T, full experiment log
```

---

### Design Decisions and Open Questions

| Decision | Options | Recommendation |
|----------|---------|---------------|
| Student ≠ Judge? | Same model / separate model | Separate is safer (avoids self-flattery), but same model is more scalable |
| Judge prompt | Fixed / learned / ensembled | Ensemble across 3–5 prompt variants, take majority |
| DPO vs other | DPO / IPO / SimPO / RLHF | Start with DPO; ablate β sensitivity |
| Hyperparameter agent | Separate LLM / same VLM | Separate LLM (text-only input is sufficient for config proposals) |
| Convergence signal | Eval benchmark / judge score / both | Both; use benchmark as ground truth check on judge drift |
| Data pool growth | Fixed / expanding | Fixed pool first; expanding pool is a natural extension |

---

### Threat Model / Key Risks

1. **Reward hacking:** Student learns to produce outputs the judge scores highly but that are actually worse. Mitigate with periodic human spot-checks and external benchmark anchoring.

2. **Judge-student collusion:** If student and judge are the same model, fine-tuning the student also shifts the judge's preferences. Mitigate by using separate model weights or freezing judge between rounds.

3. **Compounding bias:** Judge biases (verbosity, position) amplify each round. Mitigate with calibration (Component 3) and the self-improving judge loop (Component 6).

4. **Mode collapse:** DPO with high β or many rounds can cause the model to collapse to a narrow output distribution. Monitor KL divergence; agent should detect and reduce β if collapse is detected.

5. **Hallucination in judge reasoning:** Judge's visual grounding claims may themselves be hallucinated. Mitigate by requiring bounding-box citations that can be verified with an object detector as a sanity check.

---

### Positioning vs. Prior Work

| System | Self-data curation | Self-reward | Self-HPO | Judge improves | Multimodal |
|--------|-------------------|-------------|----------|----------------|------------|
| Self-Rewarding LMs (Meta) | ✗ | ✓ | ✗ | ✗ | ✗ |
| VLM-RLAIF (ACL 2024) | ✓ | ✓ | ✗ | ✗ | ✓ |
| Calibrated Self-Rewarding VLM | ✓ | ✓ | ✗ | ✗ | ✓ |
| Self-Improving VLM Judges | ✗ | ✓ | ✗ | ✓ | ✓ |
| AgentHPO | ✗ | ✗ | ✓ | ✗ | ✗ |
| **This framework** | **✓** | **✓** | **✓** | **✓** | **✓** |

The gap: no prior system closes the loop over all four axes simultaneously. The novel contribution is the joint co-evolution of student, judge, and training configuration in a single autonomous loop.

---

### Suggested Paper Structure

1. **Introduction** — motivate the full loop; contrast with human-in-the-loop RLHF cost
2. **Related Work** — organized around the 6 components above
3. **Framework** — the unified algorithm; distinguish student, judge, agent roles
4. **Calibration Module** — detail the judge calibration to address MLLM-as-a-Judge failure modes
5. **Hyperparameter Agent** — how the agent reads eval signals and proposes configs
6. **Experiments**
   - Does each component contribute? (ablation: remove HPO / remove judge improvement / remove calibration)
   - Does the full loop beat each prior system?
   - Does judge-human agreement hold across rounds? (verify no drift)
7. **Analysis** — convergence behavior, failure cases (reward hacking, collapse), qualitative examples
8. **Conclusion + Limitations**
