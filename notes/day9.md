# Day 9: GRPO on harness tasks

Status: complete. Started 2026-10-02, closed 2026-10-12. The exit check failed, and the reason is recorded.
Experiments: EXP-084 through EXP-086.

## Where we start

Day 8 is complete. LoRA SFT on 74 scripted traces raised pass^1 on the 40 Day 7 eval tasks from
0.025 to 0.375 (seed 0) and 0.467 (seed 1). The valid-call rate rose above 0.97. The gap between
the two training seeds was 0.092. The weak spot is `tests` tasks: 1 pass in 54 runs across both
seeds. Seed 1 hit the 8-turn limit on all 27 of its `tests` runs, reading files and running tests
without writing a fix.

PLAN.md offers one optional Day 9 extension. This day takes GRPO, with the task checks as the
reward. Routing to an external API is skipped.

## Session on 2026-10-02: research before the code

### Sources

- [DeepSeekMath, Shao et al. 2024](https://arxiv.org/abs/2402.03300), section 4, defines GRPO. It
  samples a group of outputs per question, drops the value model, and uses the group-normalized
  reward (r - mean(r)) / std(r) as every token's advantage under outcome supervision. It adds a KL
  penalty to a reference model with the estimator ref/pi - log(ref/pi) - 1. Its settings are a
  1e-6 learning rate and KL coefficient 0.04. Decision: group-relative advantages from a binary
  task-check reward, no value model.
- [DAPO, Yu et al. 2025](https://arxiv.org/abs/2503.14476), section 3, removes the KL term because
  "the model distribution can diverge significantly from the initial model, thus this restriction
  is not necessary". Its dynamic sampling drops groups whose accuracy is 0 or 1, because "a zero
  advantage results in zero policy gradients". It averages the loss over tokens, not samples.
  Decision: no reference model and no KL. Drop uniform groups and keep sampling until the batch
  holds only informative groups. Average the loss over every generated token in the batch.
- [Dr. GRPO, Liu et al. 2025](https://arxiv.org/abs/2503.20783) shows that dividing by the response
  length favors short correct answers and long wrong ones, and that dividing by the group standard
  deviation gives a question-level difficulty bias. Decision: advantage = r - mean(r), with no
  standard-deviation division.
- [TRL GRPOTrainer docs](https://huggingface.co/docs/trl/main/en/grpo_trainer) default to beta 0.0,
  epsilon 0.2, 8 generations, the `dapo` loss, and one optimization pass per batch. With one pass,
  the policy that sampled and the policy being updated are the same, so the clipped ratio equals 1
  and the clip never activates. Decision: one pass per batch, so the loss reduces to
  -A * log pi summed over generated tokens. octlm skips the clipping code because it would compute
  a constant.
- [Search-R1, Jin et al. 2025](https://arxiv.org/abs/2503.09516) masks retrieved tokens out of the
  RL loss so the gradient covers only model-generated tokens. Masking raised its 7B average from
  0.343 to 0.431. It used groups of 5, learning rate 1e-6 and KL 0.001. Decision: the loss covers
  only the tokens the model generated in each assistant turn. Tool results, the system prompt and
  the task are context.
- [LoRA Without Regret, Thinking Machines 2025](https://thinkingmachines.ai/blog/lora/) reports
  that rank-1 LoRA matches full fine-tuning in policy-gradient RL, because each episode carries
  O(1) bits, and that the best LoRA learning rate is about 10 times the full fine-tuning rate.
  Decision: continue training the rank-16 Day 8 adapter at 1e-5, ten times the 1e-6 used by
  DeepSeekMath, DAPO and Search-R1.

### Conflict: the plan's train split cannot give a signal

PLAN.md says "GRPO on the train-split tasks". The Day 8 SFT adapter memorized those 74 tasks: its
training loss ended at 0.0006 for seed 0 and 0.016 for seed 1. If every sample in a group passes,
every advantage is zero, and DAPO's filter drops the group. GRPO would spend its rollouts on tasks
it cannot learn from.

Decision: measure it, and train on a new pool. The probe stage runs the SFT adapter on 12 Day 8
training tasks. The GRPO pool is a new task file, `fixtures/day8/grpo-tasks.json`, on the same
`library` repository, so it shares `repo/` and `hidden/` with the SFT tasks. Its prompts, planted
bugs and new functions differ from the SFT tasks and from the eval. The pool leans toward `tests`
and `hidden` tasks, the kinds the eval says are weak. It has no `file` tasks, which already pass
above 0.7.

### Design

Each training step:

1. Take the next task from a shuffled pool and sample a group of 6 rollouts through the unchanged
   harness loop, with the same sampling settings as the eval.
2. Score each rollout with the task check: 1 for a pass, 0 otherwise.
3. If all six rewards are equal, log the group and skip it. Otherwise keep it.
4. Repeat until 4 groups are kept. If 16 groups pass without filling the batch, stop the run and
   record that the signal is too sparse.
5. For each kept rollout and each assistant turn, run the policy on the turn's exact prompt and
   reply tokens, take the log-probabilities of the reply tokens at the sampling temperature, and
   add -A times their sum to the loss. Divide by the batch's generated-token count.
6. Clip the gradient norm to 1.0 and take one AdamW step.

The rollout recomputes the prompt for each turn as the harness renders it, so the tokens in the
loss are the tokens the model saw. The same think-block issue that shaped Day 8's examples applies
here.

Known limitation. The sampler uses top-k 20 and top-p 0.8. The loss uses the full softmax at
temperature 0.7, so the behavior policy and the updated policy differ on the truncated tail. TRL
makes the same approximation.

### EXP-084: GRPO task pool and probe

Problem. GRPO needs tasks where the SFT model sometimes passes and sometimes fails.
Hypothesis. On 12 Day 8 training tasks, at least 10 groups of 4 rollouts are uniform, so the plan's
train split gives almost no gradient. On the new pool, at least a third of the tasks give a mixed
group of 4.
Baseline. None. This measures the signal.
Measurement. Per-task successes out of 4 rollouts on both sets, and the share of mixed tasks.
Stop condition. If fewer than a fifth of the new pool's tasks are mixed, the GRPO run cannot fill
its batches. Record it and stop.

### EXP-085: GRPO training

Problem. SFT taught the tool format but not debugging.
Hypothesis. GRPO raises the pool's pass rate measured by the probe before and after training.
Baseline. The probe of the pool before training, on the same retrained SFT adapter.
Measurement. Every step logs groups tried, groups kept, mean reward of all sampled rollouts, loss,
gradient norm, generated tokens and seconds. The pool probe reruns after training with the same
seeds.
Settings, frozen before the run: start from SFT seed 1 retrained on the T4, LoRA rank 16, learning
rate 1e-5 constant, AdamW betas (0.9, 0.999), no weight decay, group size 6, 4 kept groups per
step, at most 16 groups per step, 30 steps, max grad norm 1.0, float16 autocast with `GradScaler`,
no KL, one pass per batch. A wall-clock budget of 5 hours ends training early and still saves the
adapter.
Stop condition. A step that cannot fill its batch in 16 groups ends the run.

### EXP-086: held-out eval

Problem. A higher pool reward can come from memorizing the pool.
Hypothesis. GRPO raises pass^1 on the 40 Day 7 eval tasks above its SFT starting point by more than
0.092, the Day 8 gap between training seeds, and keeps the valid-call rate above 0.9.
Baseline. The retrained SFT seed-1 adapter, evaluated in the same notebook with the same seeds.
Measurement. The unchanged Day 7 eval: 40 tasks, sampling seeds 0, 1 and 2, pass^1, pass^3,
valid-call rate, success by kind, turn-limit stops.
Stop condition. Exit check: the GRPO adapter's pass^1 minus the SFT adapter's pass^1 must exceed
0.092. Otherwise record why it did not.

### Implementation

- `fixtures/day8/grpo-tasks.json` holds the GRPO pool: 33 tasks, 12 `answer`, 8 `hidden` and 13
  `tests`. It sits next to the SFT tasks so it shares `repo/` and `hidden/`. Eight new hidden tests
  went into `fixtures/day8/hidden/`. A throwaway generator built the JSON from short specs against
  the real files. Each bug fix plants a mutation the SFT tasks did not use, such as
  `MAX_DAYS + days_out` or `max(1, days_late)`. `python -m octlm.harness validate --tasks
  fixtures/day8/grpo-tasks.json` passed all 33 on the laptop: each check fails on the untouched
  repository and passes after its reference solution. The record is `runs/day9-validate.jsonl`.
- `octlm/day9.py` has two stages. `probe` runs a fixed number of seeded rollouts per task and
  records successes. `train` runs GRPO and saves the adapter in the Day 8 format, so
  `python -m octlm.day8 eval --adapter` evaluates it unchanged. `load_pool` refuses a pool whose
  prompts equal any eval or SFT prompt.
- `run_task` in `octlm/harness.py` takes an optional `turns` list and appends each turn's prompt
  and reply token IDs. The eval passes nothing, so its behavior and output are unchanged. The
  harness source hash changes.
- `reply_log_probs` runs the blocks with non-reentrant gradient checkpointing and applies
  `lm_head` only to reply positions. A full-vocabulary float32 log-softmax over a 5,600-token
  prompt would take 3.4 GB alone. A CPU check on a small decoder matched `Decoder.forward` within
  5e-7 and reached every parameter with a gradient.
- `notebooks/octlm-day9.ipynb` runs on a Kaggle T4. It retrains SFT seed 1 with the Day 8 code,
  evaluates it, probes 12 Day 8 training tasks and the GRPO pool, trains GRPO, probes the pool
  again, and evaluates the GRPO adapter. The Day 8 adapters could not be uploaded, so the SFT
  start is retrained in the same notebook, and its eval is the baseline.

### Kaggle run

A new version of the private `whynotramaa/octlm-code` dataset, uploaded 2026-10-02 11:03 UTC, adds
`octlm/day9.py`, the changed harness, the GRPO pool and its hidden tests. The private
`whynotramaa/octlm-day9` notebook version 1 was pushed on a T4 on 2026-10-02.

## Session on 2026-10-03: terminal demos

The project had measurements but nothing a visitor could watch. This session adds two live
terminal demos and recordings of them. It changes no experiment and no eval number.

### Decisions

- One module, `octlm/demo.py`, with two subcommands. Plain ANSI escape codes, no UI library. The
  demos are a stream of colored text, and a TUI framework would add a dependency for no new
  information.
- `agent` runs the real eval loop, `harness.run_task`, not a copy. `run_task` and
  `generate_turn` take an optional `watch` callback that receives each sampled token ID and each
  tool result. The eval passes nothing, so its behavior and records are unchanged. The harness
  source hash changes again.
- Token streaming decodes the whole reply so far and prints the new suffix. It holds output back
  while the text ends in U+FFFD, because one character can span two byte-level BPE tokens.
  Transformers' `TextStreamer` also decodes the whole token cache and prints the new suffix.
- The agent demo uses the eval's sampling settings from `generation_config.json` and the Day 8
  `adapter-0.pt`. The default task is `bug-low-stock`, a held-out eval task that adapter 0 passed
  on all three Kaggle seeds. It shows a failing test, a file read, a fix and a passing test.
- `stories` loads the Day 4 checkpoint through `day4.load_model`, which checks the tokenizer and
  config hashes. It samples with the Day 4 settings, temperature 0.8 and top-k 40, through
  `forward_cached`. It colors each token by the model's own probability for it at temperature 1,
  so the confident and the uncertain choices are visible. The reported tokens per second count
  model time only. The `--delay` pause that makes the stream readable is excluded.

### Harness fix: forced colors in test output

The first local run fed ANSI color codes to the model inside `run_tests` results. Python 3.14's
unittest colors its output when `FORCE_COLOR` is set, and this shell sets `FORCE_COLOR=3`. The
[Python 3.14 docs](https://docs.python.org/3/using/cmdline.html#envvar-PYTHON_COLORS) say
`PYTHON_COLORS` takes precedence over `NO_COLOR` and `FORCE_COLOR`. `test_status` now sets
`PYTHON_COLORS=0`, so tool results no longer depend on the host's environment. The Kaggle runs did
not set `FORCE_COLOR`, so the Day 7 and Day 8 numbers are unaffected. The Day 9 Kaggle run uses
the code uploaded on 2026-10-02 and does not include this change.

### Recordings

Recorded with asciinema 2.4.0 on the laptop CPU, float32, seed 0, idle gaps capped at 1.5
seconds. GIFs rendered with agg 1.9.0. Files are in `web/public/demo/`.

| Recording | Result |
| --- | --- |
| `agent-lora` | PASS in 7 turns, 6 of 6 calls valid, 6.5 tokens/s with prefill |
| `agent-base` | FAIL in 1 turn. It answers without a tool call, the Day 7 failure mode |
| `stories` | 3 stories of 200 tokens, 144 to 161 tokens/s model time, sample perplexity 1.27 to 1.78 |

One CPU run is one sample. It illustrates the Day 8 result. It does not measure it. The pass rates
stay those in `notes/day8.md`. An earlier CPU run of the same command, before the color fix, also
passed, in 8 turns.

The stories recording uses seed 1. Seed 0's third story ended with the dog eating the cat, which is
a fine sample from a 26M model but a poor first impression. Both seeds stop at the 200-token cap
mid-sentence, as the Day 4 samples did.

## Session on 2026-10-04: rewrite the interview preparation guide

The user requested a rewrite of `INTERVIEW.md` as interview rounds, with a question-only pass and
a second pass of candidate answers. That explicit file request takes precedence over the rule
that keeps project prose in day notes. This entry records the documentation work. It starts no
experiment and changes no phase status.

Read `PLAN.md`, `day-wise.md`, the existing guide, and Days 1 through 9 before drafting. Use the
day notes for measured results and the implementation for formulas and boundary behavior. Keep
the unanswered Day 9 result visible. Apply Technical Writing and Unslop to the rewrite.

Check that every question has one matching answer, internal links resolve, local evidence links
exist, and the answers distinguish measurements from explanations and proposed work. In particular,
describe path checks separately from operating-system isolation, and keep the adapter and precision
confounds in the Day 8 comparison. The guide is preparation material, not a new result record.

### Correct the aggregate bug-fix count from the saved runs

The interview rewrite exposed a disagreement in the existing records. The Day 8 table reports
`tests` success of 0.111 for seed 0 and zero for seed 1. Its prose and the Day 9 introduction give
different aggregate counts. Recounting `day7_run` rows with `kind == "tests"` in
`runs/kaggle-day8/eval-0.jsonl` and `eval-1.jsonl` gives 27 trials per adapter. Seed 0 passes three,
all on `bug-low-stock`; seed 1 passes zero. The combined result is three successes in 54 trials,
not one. The interview answer uses these saved-run counts and links to both files. This corrects
the summary wording and changes no experiment output or conclusion about weak debugging.

### Result and verification

`INTERVIEW.md` now has 12 rounds and 120 questions. Pass 1 is the question-only interview; Pass 2
contains the matching first-person answers. Answers cover the underlying ML concepts, implementation
choices, measured results, failures, and broader design follow-ups. Their lengths range from 72 to
127 words, with a median of 97 words.

A document check verified consecutive numbering, identical question and answer titles, 120 unique
answer anchors, every internal question link, and 38 local evidence links. The Unslop review checked
the wording and punctuation. `git diff --check` passes. No model, task fixture, training setting, or
experiment result changed, so no training or GPU measurement was rerun. Keep the guide rewrite.

## Session on 2026-10-12: Kaggle results and close

Version 1 of the private `whynotramaa/octlm-day9` notebook finished on a T4. `kaggle kernels output`
fetched the records into `runs/kaggle-day9/` and the two adapters into `artifacts/day9/`. The
notebook ran the code uploaded on 2026-10-02, without the 2026-10-03 color fix, which the Kaggle
environment did not need.

### Retrained SFT start

SFT seed 1 retrained in 286 seconds, 84 steps, adapter `f44d5800…`. On the Day 7 eval it scores
pass^1 0.517 (0.500, 0.500, 0.550 per sampling seed), pass^3 0.475 and a valid-call rate of 0.982.
The Day 8 seed-1 adapter scored 0.467 with the same code and seed. T4 training is not
bit-reproducible (Day 8, EXP-083 rerun), so a retrain of one seed moves pass^1 by 0.05. That is
below the 0.092 gap between seeds. `tests` success is 0 of 27 again, and 35 of 120 runs stop at the
turn limit.

### EXP-084 result: the probe

| Task set | Tasks | Pass rate, 4 samples each | Mixed tasks |
| --- | ---: | ---: | ---: |
| Day 8 SFT tasks | 12 | 0.813 | 1 |
| GRPO pool | 33 | 0.394 | 7 |

The SFT-task hypothesis held. Eleven of 12 groups were uniform. Ten passed 4 of 4, and two `answer`
tasks failed 4 of 4.

The pool hypothesis failed. It needed at least 11 mixed tasks and got 7, which is 0.21 of the
pool. That is just above the one-fifth stop condition, so training went ahead.

The mixed tasks are four `answer` and three `hidden` tasks. None is a `tests` task. Of the 13
`tests` tasks, 5 passed 4 of 4 and 8 passed 0 of 4. Debugging is the skill this day set out to
improve, and the probe showed that the SFT model either always or never solves each bug. A
pass-or-fail reward gives no gradient on a task the model never passes.

### EXP-085 result: zero optimizer steps

Step 1 sampled 16 groups of 6 rollouts in 1,501 seconds, kept 3, and hit the sparse stop. No
gradient step ran. The saved `grpo.pt` holds the same 392 tensors as `sft-1.pt`, bit for bit. Its
file hash differs only because the metadata records `grpo_steps: 0` and the pool hash. Mean reward
over the 96 rollouts was 0.5. Peak memory was 1.95 GB.

The probe predicted this. If each task's pass rate is its probe rate, the chance that a group of 6
is mixed is 1 - p^6 - (1 - p)^6. Averaged over the pool, that is 0.179 per group, or 2.86 kept
groups expected in 16. The batch needed 4. The task order comes from `random.Random(0)`.
Reshuffling the pool locally gives the 16 tasks step 1 drew, and the probe calls 2 of them mixed.

The settings frozen before the run could not have worked. They were set before the probe, and the
EXP-084 stop condition checked the wrong number. It asked for a fifth of tasks to be mixed in groups
of 4. The batch rule needs a quarter of groups of 6 to be mixed (4 kept in at most 16). The time
budget was also out of reach. One rollout took 15.6 seconds. Thirty steps at the measured keep rate
need about 670 groups, or 17 hours. Five hours buys about 9 steps.

### EXP-086 result: held-out eval

| Measure | SFT start | GRPO, 0 steps |
| --- | ---: | ---: |
| pass^1 mean | 0.517 | 0.517 |
| pass^1 per sampling seed | 0.500, 0.500, 0.550 | 0.500, 0.500, 0.550 |
| pass^3 | 0.475 | 0.475 |
| Valid-call rate | 0.982 | 0.981 |
| `answer`, `file`, `hidden`, `tests` success | 0.595, 0.926, 0.500, 0 | same |
| Runs stopped by the turn limit | 35 of 120 | 35 of 120 |
| Tool calls | 488 | 485 |

The difference is 0.000. The exit check needs more than 0.092, so it fails.

Because the weights are identical, this pair measures run-to-run GPU noise and nothing else. Two of
the 120 runs differ in calls, turns or final answer, and no run changes its pass or fail. The pool
probe after "training" also ran the same weights. It moved one rollout of 132, `g-graz` from 0 of
4 to 1 of 4, which made 8 mixed tasks instead of 7. The same seeds on the same T4 give nearly the
same rollouts, not exactly the same ones.

### What a rerun would change

None of this was run. These are the next experiments, in order of cost.

1. Size the batch from the probe. With 7 of 33 tasks mixed, accept 2 groups per step, or raise the
   group cap to 24.
2. Drop tasks the probe shows at 0 of 4 or 4 of 4, and train only on mixed tasks. The pool is then
   7 tasks, and the eval has to show that the gain is not memorization.
3. Give partial credit on `tests` tasks, such as the fraction of hidden tests passed. A bug the
   model never fixes would then still give different rewards within a group. This changes the
   reward, so it is a new experiment, not a fix to this one.

Option 3 is the only one that addresses `tests` tasks. Options 1 and 2 would train on `answer` and
`hidden` tasks, which SFT already handles half the time.

## Exit check

- [x] EXP-084. Probe ran on both task sets. The SFT tasks gave 1 mixed group in 12. The pool gave 7
  in 33, above the one-fifth stop condition, and no mixed `tests` task.
- [x] EXP-085. Training ran and stopped on the sparse condition at step 1, with 3 of 4 groups kept.
  No optimizer step ran.
- [x] EXP-086. Held-out eval ran on both adapters. pass^1 changed by 0.000, not by more than 0.092.
  The check fails, and the reason is recorded above. A binary task reward gave too few mixed groups
  for the frozen batch rule, and none on `tests` tasks.

Day 9 is complete with a negative result. GRPO did not change the model. The Day 8 SFT adapter
remains the best agent.

## Session on 2026-10-12: publish the Day 9 explanations

The web journal has two Day 9 posts. `grpo-from-the-task-check` covers the reward, the advantage,
the loss and the EXP-084 probe. `grpo-zero-steps` covers EXP-085 and EXP-086. Every number comes
from the exported runs, and the expected keep rate is computed from the probe in the page.
`web/scripts/export.py` exports `runs/kaggle-day9/*.jsonl` as `day9-*.json`.

`mixedChance` in `web/src/lib/grpo.ts` gives the chance a group is mixed at a given pass rate. The
new `MixedOdds` widget shows each pool task's probe and that chance for a chosen group size. The
landing page now shows Day 9 as closed with a failed exit check. Astro builds 46 pages. The parity
tests were not run, and the UI was not inspected in a browser.
