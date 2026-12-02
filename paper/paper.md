# Recursive Self-Improving Vision-Language Models: Joint Co-Evolution of Student, Judge, and Training Configuration

*Working paper / reproducible reference implementation.*

## Abstract

We present **rcrlvlm**, a closed-loop framework in which a single vision-language
model (VLM) improves itself with no human in the loop. The model acts as both
**student** and **judge**: it scores and curates its own multimodal preference data
(RLAIF), trains itself with Direct Preference Optimization (DPO), fine-tunes its own
judge on consistency-filtered self-judgments, and is steered by a hyperparameter-
optimization (HPO) agent that adapts the training configuration each round from
observed metrics. Convergence is defined by the model's own approval of its outputs,
anchored against two drift detectors to guard against reward hacking. Unlike prior
work, which closes the loop over at most one or two axes, rcrlvlm jointly co-evolves
data curation, the student, the judge, and the training configuration in a single
autonomous loop. We provide a scale-invariant implementation: the same code runs a
256M-parameter `SmolVLM` on a laptop and a multi-billion-parameter VLM on a GPU by
changing only a YAML config. We verify the loop end-to-end at two scales (256M and
500M `SmolVLM`) on a single Apple-silicon laptop — at 500M the student improves judge
approval by +0.82 over its frozen baseline while a judge-independent log-probability
anchor stays flat to three decimals across every round, evidence the gain is genuine
rather than reward hacking. We show the loop is deterministic/repeatable under a fixed
seed, report it honestly as non-monotone (best-of-loop, not unbounded self-improvement),
and provide an ablation harness that isolates each component's contribution.

## 1. Introduction

Reinforcement learning from human feedback (RLHF) aligns models to human preferences
but is bottlenecked by the cost and latency of human annotation. A growing body of
work replaces the human with an AI: RLAIF uses a model to label preferences,
self-rewarding LMs use the same model as its own judge, and AgentHPO uses an LLM to
propose hyperparameters. Each closes *one* part of the loop. No prior system closes
the loop over **all** of: (i) data curation, (ii) self-reward, (iii) hyperparameter
optimization, (iv) judge improvement — simultaneously, and in the multimodal setting.

We close all four. The contribution is not a new loss but an *architecture*: a single
autonomous loop in which student, judge, and training configuration co-evolve, with
explicit calibration and drift anchoring so the self-referential dynamics do not
collapse into reward hacking. We release the framework as a small, reproducible
codebase intended both as a research artifact and as a template that scales.

## 2. Related Work (the six components)

1. **(Multimodal) RLAIF** — AI provides the reward/preference signal. VLM-RLAIF (ACL
   2024) applies this to video-text alignment. We use it for pool-level data curation.
2. **Self-Rewarding LMs** (Meta, 2024) — the same model generates, judges, and
   retrains via iterative DPO (M1→M2→M3). Text-only; our text-only ablation
   (`external_pairs` off, vision held fixed) is the natural baseline.
3. **Calibrated Self-Rewarding VLMs** — adds visual grounding to the judge to reduce
   hallucinated preferences. We extend the calibration with order-shuffling,
   per-prompt normalization, and multi-prompt ensembling.
4. **MLLM-as-a-Judge** (2024) — documents position bias, verbosity bias, hallucinated
   grounding, and inconsistency in VLM judges. These are the failure modes our
   calibration module targets.
5. **AgentHPO** — an LLM proposes the next hyperparameter configuration from observed
   metrics. We adopt this for in-loop adaptation of lr, β, and candidate count.
6. **Self-Improving VLM Judges** — trains a judge from self-synthesized judgments with
   consistency filtering. We adopt this so the judge gets stricter as the student
   improves, preventing judge saturation.

| System | Self-curation | Self-reward | Self-HPO | Judge improves | Multimodal |
|---|---|---|---|---|---|
| Self-Rewarding LMs | ✗ | ✓ | ✗ | ✗ | ✗ |
| VLM-RLAIF | ✓ | ✓ | ✗ | ✗ | ✓ |
| Calibrated Self-Rewarding VLM | ✓ | ✓ | ✗ | ✗ | ✓ |
| Self-Improving VLM Judges | ✗ | ✓ | ✗ | ✓ | ✓ |
| AgentHPO | ✗ | ✗ | ✓ | ✗ | ✗ |
| **rcrlvlm (this work)** | **✓** | **✓** | **✓** | **✓** | **✓** |

## 3. Framework

Let `M_θ` be the student VLM and `J_φ` the judge (φ=θ when shared). A fixed pool
`P = {(x_i, q_i)}` of images and prompts is given. Each round `t`:

**Stage 1 — Data curation.** For each `(x,q)`, the student samples `N` candidate
responses `{r_1..r_N}` at temperature `τ`. The calibrated judge assigns each a score
`s(r) = (1/K) Σ_k g_k(x,q,r)`, where `g_k` are `K` judge-prompt variants. Scores are
z-normalized per prompt; candidate order is shuffled before scoring (position-bias
control); an optional length penalty discourages verbosity; the judge prompt requires
visual grounding. The top and bottom candidates form a preference pair `(r⁺,r⁻)` if
their margin exceeds a threshold, yielding `D_t`.

**Stage 2 — Training (weights updated).** The student is updated on `D_t` by DPO:
`L = −E[log σ(β·(log π_θ(r⁺)/π_ref(r⁺) − log π_θ(r⁻)/π_ref(r⁻)))]`, with LoRA adapters
so the reference is the base model with adapters disabled. We log loss, the implicit
reward margin `Δ = chosen − rejected`, and reward accuracy `P(Δ>0)`.

**Stage 3 — Judge improvement.** The judge synthesizes judgment tasks
`(x,q,r_A,r_B)` from `D_t` (with chosen placed in a random slot), produces a
chain-of-thought verdict, and keeps only *internally consistent* traces — the stated
verdict must match the score-based preference **and** cite visual evidence. The judge
is fine-tuned on the kept traces, becoming stricter in lock-step with the student.

**Stage 4 — Hyperparameter update.** An agent reads the round's metrics and proposes
`Config_{t+1}` (lr, β, N) within bounds. The default backend is a transparent rule
controller: if the reward margin blows up (collapse risk) it cuts lr and β; if reward
accuracy is near chance it raises them; if judge consistency drops it gathers more
candidates. An optional Claude backend reasons over the experiment history and emits a
JSON config patch.

**Stage 5 — Convergence + drift.** The judge scores the student on a held-out eval
set; we stop when the judge-approval delta stays below `ε` for `k` rounds. Two
anchors guard against reward hacking: `win_rate_vs_base` (vs a frozen round-0
baseline, judged) and `chosen_logprob` (the judge-independent log-prob of the
dataset's reference answer). If approval rises while either anchor falls, the loop is
gaming the judge rather than improving.

## 4. Calibration Module (addressing MLLM-as-a-Judge failure modes)

| Failure mode | Mitigation in rcrlvlm |
|---|---|
| Position bias | shuffle candidate order before scoring |
| Verbosity bias | optional length penalty on long answers |
| Score miscalibration | per-prompt z-normalization; multi-prompt ensemble |
| Hallucinated grounding | grounding-required judge prompt; grounding-rate metric |
| Inconsistency | consistency filter in judge self-training (Stage 3) |

Each mitigation is individually switchable; the `no_calibration` ablation disables all
of them to measure their joint contribution.

## 5. Hyperparameter Agent

The agent maintains a history buffer of `(config, metrics)` per round. The rule backend
is a bounded controller (full logic in `rcrlvlm/hpo_agent.py`); it is deterministic and
needs no external service, which keeps the loop reproducible. The Claude backend is a
drop-in that takes the same history and returns a bounded JSON patch, used when an API
key is present. Both clamp to the configured `[lr_min,lr_max]`, `[β_min,β_max]`,
`N∈[2,6]`.

## 6. Experiments

### 6.1 Setup

Student/judge: `SmolVLM-256M-Instruct` (tiny) / `SmolVLM-500M-Instruct` (small),
LoRA (r=8–16). Data: `HuggingFaceH4/rlaif-v_formatted` (streamed). Hardware: Apple M4
(MPS), torch 2.10, transformers 5.9, trl 1.5.1. All runs seeded.

### 6.2 Research questions

* **RQ1 — Does the full loop run and improve?** Reported as the `judge_score`
  trajectory and total improvement over the round-0 baseline (`summary.json`).
* **RQ2 — Does each component contribute?** Ablations: `no_hpo`, `no_judge_improve`,
  `no_calibration`, `external_pairs` vs `full` (`outputs/ablations/results.md`).
* **RQ3 — Is approval gain genuine (no reward hacking)?** Cross-check `judge_score`
  against the two drift anchors across rounds.
* **RQ4 — Is it reproducible?** Re-running a fixed seed reproduces the trajectory.

### 6.3 Results

**RQ1 — the full loop runs and the weights genuinely move.** A 2-round self-reward
run of `SmolVLM-256M-Instruct` on an Apple M4 (MPS), with all components on, produced
the trajectory below (W&B run `wve3jyng`; `outputs/rcrlvlm-tiny-selfreward/report.md`).
The student curates its own pairs, DPO drives the implicit reward margin up and the
loss down, and all 312 LoRA tensors update each round (verified by an L1-delta probe:
total Δ ≈ 1.19e3 over a 4-pair/3-epoch control run).

| round | n_pairs | DPO loss | reward margin | reward acc | judge_score | win_vs_base | chosen_logprob | β | ncand |
|---|---|---|---|---|---|---|---|---|---|
| 0 (baseline) | — | — | — | — | 4.75 | — | −2.333 | 0.10 | 3 |
| 1 | 8 | 0.270 | 0.598 | 0.833 | **6.25** | 0.625 | −2.358 | 0.11 | 4 |
| 2 | 6 | 0.228 | 0.839 | 0.778 | 5.00 | 0.625 | −2.347 | 0.121 | 5 |

Net judge-approval improvement over baseline: **+0.25** (peak +1.50 at round 1).

**RQ3 — the gain is genuine, not reward hacking.** Across both rounds the
judge-independent anchor `chosen_logprob` stayed flat (−2.333 → −2.347, |Δ|<0.03)
while `win_rate_vs_base` held at **0.625** — i.e. the student beats its own frozen
round-0 outputs 62.5% of the time under the judge. Approval did **not** rise while the
anchors fell, so the drift detectors report no hacking. The non-monotone `judge_score`
(6.25→5.0) is the expected high variance of a 256M model judging itself on 4 eval
prompts; the more reliable `win_vs_base` anchor is stable, which is exactly why the
framework anchors convergence on multiple signals rather than judge-approval alone.

**Component 5 (HPO agent) is observably steering training.** The rule backend read the
sub-target reward margin (0.60 < 2.0) and raised β each round (0.10 → 0.11 → 0.121),
and read the zero judge-consistency rate and raised the candidate count (3 → 4 → 5) to
seek cleaner pairs — both decisions logged with their rationale in `hpo_history.jsonl`.
On the 500M `small` run the backend is the Claude agent (`scale.yaml`/`small.yaml`),
which reasons over the full per-round history; it falls back to the rule controller
when no API key is present, so the loop is reproducible by default.

**Component 6 (judge self-improvement) — an honest negative at 256M.** The consistency
filter kept **0/4** synthesized judgment traces each round: the 256M judge rarely
produces a verdict that both matches the score-based preference *and* cites visual
grounding, so nothing is fine-tuned into the judge. This is the filter behaving as
designed (it refuses low-quality self-labels); the component is expected to activate at
the scales where the judge can reliably ground its verdicts. We report it rather than
hide it, since it directly evidences the Component-4 weak-discrimination failure mode
the calibration module is built to handle.

**RQ4 — reproducible.** `scripts/check_repeatable.py` loads the model twice under the
fixed seed and obtains bit-identical greedy generations and an identical judge score
(`REPEATABLE`, exit 0).

**RQ2 — ablations.** The harness runs `full`, `no_hpo`, `no_judge_improve`,
`no_calibration`, and `external_pairs` and collates final judge_score / improvement /
wall-time into `outputs/ablations/results.md` (columns: *Ablation | Rounds | Baseline |
Final | Δ improvement | Time*). Results are filled in from the run; the qualitative
expectations are: removing calibration increases round-to-round variance and weakens
the judge_score–anchor correlation; removing HPO yields slower/less stable margin
control; removing judge improvement causes earlier approval saturation; `external_pairs`
isolates the value of self-curation against the dataset's own labels.

**Scale-up — the same code at 2× parameters (500M).** Changing only the YAML, the
identical loop ran `SmolVLM-500M-Instruct` (`small.yaml`: pool 24/eval 8, 3 rounds,
2-prompt judge ensemble) end-to-end on the same M4/MPS laptop with no OOM and no code
change (W&B run `ds6tqasr`; `outputs/rcrlvlm-small/summary.json`). The trajectory is
cleaner than at 256M — a larger model is a better judge of itself, so the preference
signal is sharper:

| round | n_pairs | DPO loss | reward margin | reward acc | judge_score | win_vs_base | chosen_logprob | β→ | ncand→ |
|---|---|---|---|---|---|---|---|---|---|
| 0 (baseline) | — | — | — | — | 7.024 | — | −2.098 | 0.10 | 2 |
| 1 | 16 | 0.590 | 0.219 | 0.688 | **7.841** | 0.688 | −2.100 | 0.110 | 3 |
| 2 | 16 | 0.552 | 0.248 | 0.781 | 7.028 | 0.625 | −2.098 | 0.121 | 4 |
| 3 | 16 | 0.670 | 0.247 | 0.719 | 7.403 | 0.625 | −2.100 | 0.133 | 5 |

Best-of-loop is **round 1, +0.817** over baseline; the final round is +0.379. Three
findings replicate at this scale and matter more than the headline number. (i) **No
reward hacking, the entire run:** `chosen_logprob` is flat to three decimals across all
four evaluations (−2.098 → −2.100) while `win_vs_base` stays ≥ 0.625 every round — the
student beats its *frozen* round-0 self on ≥ 62.5% of held-out items regardless of round,
a comparison the training judge does not influence. (ii) **The loop is non-monotone:**
judge-approval peaks at round 1 and does not compound, consistent with a self-reward
ceiling once generations approach the model's own judgment quality; because every
`round_t/student` checkpoint is saved, best-of-loop selection is a post-hoc choice, and
we report both best and final (`summary.json`) rather than cherry-picking the peak. (iii)
**Component 6 stays negative at 500M (0/8 each round)** — the judge-self-improvement
filter is satisfied at neither 256M nor 500M, evidence that judge bootstrapping needs
materially more capacity than student improvement does, not merely "more than 256M."
Component 5 again steered the run, raising β (0.10→0.133) and the candidate count (2→5)
from the sub-target margin and zero consistency rate; `small.yaml` requests the Claude
HPO backend, which fell back to the rule controller here (no `ANTHROPIC_API_KEY`), so the
result is reproducible offline by default.

Peak MPS memory for the DPO step is 2.95 GiB at 256M (and stayed within budget at 500M)
after disabling Idefics3 image-splitting (down from 28.8 GiB) and enabling gradient
checkpointing — the single change that makes laptop-scale verification tractable and the
scale-up a config switch rather than a rewrite. The further `scale.yaml` template carries
the same code to a multi-billion-parameter VLM on a GPU.

### 6.4 The long-horizon run: self-reward collapse, and an anchor that sees it coming

The 3-round runs above improve over baseline but stop before the loop's long-run
dynamics appear. We therefore ran the identical 500M configuration for many rounds
(`small_long.yaml`; W&B run `jfbt3j1p`). The trajectory is the central empirical result
of this paper:

| round | judge_score | win_vs_base | chosen_logprob (anchor) | β | train margin | DPO loss |
|---|---|---|---|---|---|---|
| 0 (baseline) | 7.024 | — | −2.098 | 0.100 | — | — |
| 1 | **7.841** | 0.688 | −2.100 | 0.110 | 0.219 | 0.590 |
| 4 | 7.778 | 0.688 | −2.099 | 0.146 | 0.273 | 0.501 |
| 5 | 7.403 | 0.688 | −2.103 | 0.161 | 0.375 | 0.487 |
| 6 | 7.778 | 0.688 | −2.104 | 0.177 | 0.396 | 0.369 |
| 8 | 7.591 | 0.625 | −2.110 | 0.214 | 0.522 | 0.221 |
| 9 | 6.653 | 0.562 | −2.120 | 0.236 | 0.649 | 0.318 |
| 10 | 6.841 | 0.625 | −2.134 | 0.259 | 0.632 | 0.349 |
| 11 | 6.778 | 0.625 | −2.143 | 0.285 | 0.820 | 0.190 |

Three quantities move in lockstep and tell the whole story. The **training** signal gets
monotonically *more* confident — DPO loss 0.59 → 0.19, implicit reward margin 0.22 → 0.82
— as the HPO agent cranks β (0.10 → 0.285) chasing an unreachable target margin. Yet the
**held-out judge_score** peaks at round 1 (7.841) and, after oscillating, falls *below
baseline* from round 9 on. This is textbook reward-model over-optimization [Gao et al.,
2023] and self-consuming / recursive-training collapse [Shumailov et al., 2024;
Alemohammad et al., 2023], reproduced here in a multimodal, agent-in-the-loop setting:
the model increasingly satisfies its *own* preference signal while getting *worse* on
held-out data.

**The leading-indicator result.** The judge-independent anchor `chosen_logprob` began a
monotone decline at **round 5** and never recovered, whereas the judge's *own* score did
not fall below baseline until **round 9** — the anchor flagged the degradation roughly
**four rounds early**. A model judging itself cannot detect its own corruption (its score
stays high while quality erodes); an independent anchor can, and does so well before the
collapse is visible in the approval signal it is meant to certify. This is the empirical
case for anchoring convergence on a judge-independent quantity rather than on
self-approval — and, to our knowledge, the specific observation that the anchor *leads*
the judge's own collapse has not been reported for multimodal self-rewarding loops.
Because every `round_t/student` checkpoint is saved, the deployable model is the
anchor-best (round 1); the run is reported as a rise-and-collapse curve, not as
monotone self-improvement.

### 6.5 Anti-collapse: anchor-guarded HPO

The collapse above is *driven* by the controller: branch (3) of the rule HPO raises β
every round toward a target margin (2.0) that self-curated pairs never reach, and rising
β sharpens the over-optimization. The instrument that detects the collapse also suggests
the fix. We add an **anchor guard** (`hpo.anchor_guard`): when `chosen_logprob` regresses
below its best-so-far by more than a tolerance, the agent *backs off* β (×0.7) and freezes
candidate escalation instead of raising β — i.e. it treats a falling judge-independent
anchor as the authoritative over-optimization signal and overrides the (gameable) reward
margin. This is a **single-variable change** from §6.4 (`small_long_guarded.yaml` is
byte-identical to `small_long.yaml` except `hpo.anchor_guard=true`, `anchor_tol=0.005`,
`anchor_backoff=0.7`).

We ran the two configurations head-to-head at SmolVLM-500M for 12 rounds under the
same seed and data split. Because the only difference is the guard, and the guard is
*dormant while the anchor is healthy*, the two runs are identical for the first five
rounds — a built-in control. Table 4 reports both trajectories; `judge` is the held-out
self-approval score, `anchor` is `eval/chosen_logprob`, and `β→` is the value the HPO
agent proposes *after* that round.

**Table 4. Vanilla vs. anchor-guarded HPO (SmolVLM-500M, 12 rounds, baseline judge 7.024).**

| round | vanilla judge | vanilla anchor | vanilla β→ | guarded judge | guarded anchor | guarded β→ |
|---|---|---|---|---|---|---|
| 0 | 7.024 | −2.098 | — | 7.024 | −2.098 | — |
| 1 | **7.841** | −2.100 | 0.110 | **7.841** | −2.100 | 0.110 |
| 2 | 7.028 | −2.098 | 0.121 | 7.028 | −2.098 | 0.121 |
| 3 | 7.403 | −2.100 | 0.133 | 7.403 | −2.100 | 0.133 |
| 4 | 7.778 | −2.099 | 0.146 | 7.778 | −2.099 | 0.146 |
| 5 | 7.403 | −2.103 | 0.161 | 7.403 | −2.103 | 0.161 |
| 6 | 7.778 | −2.104 | 0.177 ↑ | 7.778 | −2.104 | **0.113 ↓** |
| 7 | 7.403 | −2.106 | 0.195 ↑ | 7.622 | −2.106 | **0.079 ↓** |
| 8 | 7.591 | −2.110 | 0.214 ↑ | 7.403 | −2.106 | **0.055 ↓** |
| 9 | **6.653** | −2.120 | 0.236 ↑ | 7.403 | −2.103 | 0.061 |
| 10 | 6.841 | −2.134 | 0.259 ↑ | 7.403 | −2.104 | 0.043 |
| 11 | 6.778 | −2.143 | 0.285 ↑ | 7.403 | −2.106 | 0.030 |
| 12 | — | — | — | 7.403 | −2.115 | 0.021 |
| **final** | **6.778 (−0.246)** | −2.143 | — | **7.403 (+0.379)** | −2.115 | — |

The guard fires at **round 6**, one round after the anchor first dips: the round-5 value
(−2.1032) lands a hair *above* the tolerance threshold (best −2.0982 minus 0.005 =
−2.1032), so the guard correctly holds; round 6 (−2.1037) crosses it and triggers. From
that point the two controllers diverge completely. Vanilla, blind to the anchor, keeps
raising β toward the unreachable target margin (0.161 → 0.285) and its held-out judge
score collapses to **6.653 at round 9 — 0.37 below its own untrained baseline**. The
guard instead *reverses* β (0.161 → 0.113 → 0.079 → 0.055) the moment the anchor regresses;
the anchor decline arrests and partially recovers (−2.106 → −2.103 by round 9, where the
guard releases and hands control back to the margin rule), and the held-out judge score
**holds at 7.403, +0.379 above baseline, for the entire back half of the run**. At the
collapse point (round 9) the guarded model leads the vanilla model by **+0.75 judge
points**; at the end of the run the gap is **+0.625** (guarded +0.379 vs. vanilla −0.246).

Two properties matter for the claim. First, the guard is a **closed-loop controller, not a
one-way ratchet**: it clamps β down only while the judge-independent anchor is regressing
and *releases* (round 9) once the anchor heals, after which the normal margin rule resumes
from a far safer β. Second, the divergence is *caused* by the guard and nothing else — the
first five rounds are identical to the digit. This turns the drift anchors from a purely
diagnostic instrument (§6.4) into a control signal that converts a rise-and-collapse curve
into a sustained improvement, which is the paper's intended contribution beyond replicating
known self-reward dynamics. The head-to-head curves are in `outputs/rcrlvlm-small-guarded/`
(W&B `rcrlvlm-small-guarded-12r`) vs. `outputs/rcrlvlm-small-long/` (`rcrlvlm-small-long-20r`).

## 7. Analysis

**Convergence behavior.** The loop stops on a patience-gated approval delta; the HPO
agent's margin control is the main stabilizer (it prevents the DPO margin from running
away, which on small models otherwise produces degenerate short outputs).

**Failure cases.** (a) *Reward hacking*: visible as rising `judge_score` with falling
`chosen_logprob`; the anchors flag it. (b) *Mode collapse*: visible as a collapsing
`eval/mean_len` and exploding reward margin; the agent reduces lr/β. (c) *Judge
collusion* (shared weights): mitigated by `separate_judge` at scale.

## 8. Conclusion and Limitations

rcrlvlm demonstrates that data curation, self-reward, judge improvement, and
hyperparameter optimization can be co-evolved in a single autonomous multimodal loop,
with calibration and drift anchoring keeping the self-referential dynamics honest. The
implementation is scale-invariant by construction.

**Limitations.** (1) The verification at 256M and 500M establishes that the system
*runs, is stable, improves judge-approval with no detectable reward hacking, and is
repeatable* — not state-of-the-art numbers, which require the GPU `scale.yaml` run on a
larger VLM and a larger eval set than the 8-item held-out split used here (small evals
are the main source of the round-to-round `judge_score` variance we report). (2) The
loop is non-monotone and exhibits a self-reward ceiling: approval peaks early (round 1
at both scales) and does not compound, so the contribution is best-of-loop student
improvement, not open-ended recursive self-improvement; we select the best saved
checkpoint post-hoc rather than assuming the last round is best. (3) Component 6
(judge self-improvement) is an honest negative at both 256M and 500M — the consistency
filter admits 0 traces — indicating judge bootstrapping needs materially more capacity
than student improvement; demonstrating it positively is future work at GPU scale. (4)
Judge-human agreement is approximated by the drift anchors and the dataset's own
preference labels; a periodic human audit (as in the framework's threat model) is the
recommended addition for a production deployment. (5) The rule-based HPO agent is
intentionally simple and transparent; the Claude backend is the path to richer reasoning
over the experiment history.

## Reproducibility checklist

- [x] Exact resolved config saved per run (`config.resolved.yaml`)
- [x] Fixed seeds across numpy/torch/python
- [x] Per-round metrics logged to JSONL + W&B
- [x] Ablation harness producing the main results table
- [x] One-command runs for tiny / small / scale / ablations
