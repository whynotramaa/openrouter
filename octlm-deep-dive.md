# About octlm, end to end

octlm is a language model project written from scratch in PyTorch. It starts with a character tokenizer and a 541,952-parameter decoder, and it ends with Qwen3-0.6B loaded from raw weights, run as a coding agent, fine-tuned with LoRA, and trained with GRPO. Each of the nine days asks one question, runs one measured experiment, and records the result in `notes/dayN.md`, including the days where the result was flat or the exit check failed.

This document explains how the pieces work and why they were built the way they were. It follows the code in `octlm/`, the experiments in `notes/`, and the fixtures in `fixtures/`. The numbers come from the notes at commit `82d5fc8` ("day 9 - grpo, flat result").

## How the repository is laid out

The core library is five files. Everything else is one script per day that imports them.

| File | Lines | What it holds |
| --- | ---: | --- |
| `octlm/tokenizer.py` | 371 | Character tokenizer, byte-level BPE, pre-tokenizer |
| `octlm/model.py` | 639 | `DecoderConfig`, `Decoder`, attention variants, KV cache, sampling |
| `octlm/train.py` | 402 | Training loop, LR schedule, bits-per-byte eval, checkpoints |
| `octlm/config.py` | 94 | TOML loader and config fingerprint |
| `octlm/corpus.py` | 167 | Day 2 corpus of Gutenberg books and Python sources |
| `octlm/day2.py` to `day5.py` | 1,300 | Ablations, attention benchmarks, TinyStories, MTP, cache, int8 |
| `octlm/day6.py` | 669 | Qwen3 loader, tokenizer and chat template, parity checks |
| `octlm/harness.py` | 506 | Tools, agent loop, task checks, pass^k eval |
| `octlm/day8.py` | 324 | LoRA, scripted traces, SFT, merge and int8 |
| `octlm/day9.py` | 228 | GRPO probe and training |
| `octlm/demo.py` | 194 | Terminal demos for the stories model and the agent |

`configs/day1.toml` to `day5.toml` hold model and training settings. `notebooks/` holds the Colab and Kaggle notebooks that ran every GPU job on a T4, because the development laptop overheats under training load. `web/` is an Astro site that publishes the build log at https://web-opal-pi-96.vercel.app.

To regenerate the line counts, run `wc -l octlm/*.py`.

## The rules every experiment follows

The code has habits that repeat across all nine days. They matter more in an interview than any single result, because they are why the results can be trusted.

- Every run appends JSON lines to a file under `runs/`. Each script refuses to start if its output file already exists, so a measurement is never overwritten.
- Every input carries a SHA-256 fingerprint. The config, the tokenizer, the dataset, the Qwen snapshot, the task file, and the source files all get hashed into the run record. A checkpoint resume fails if any of those hashes differ.
- A change counts as a win only when it beats the seed spread. Day 2 and Day 5 train each variant on three seeds and compare the gap between variants with the gap between seeds of the same variant.
- Each day writes its exit check before the run. Day 9 failed its exit check, and the notes say so and explain why.
- Settings are frozen before the run. When a frozen setting turns out to be wrong, the notes record it as a flaw and propose a new experiment instead of changing the setting and rerunning.

## Day 1: tokenizers and a training loop you can resume

### The pre-tokenizer

`pretokenize` in `tokenizer.py` splits text into runs of one character class. The four classes are whitespace, letters with marks and the underscore, digits, and everything else. `"def add(x"` becomes `def`, ` `, `add`, `(`, `x`. Each run is encoded as UTF-8 bytes. BPE never merges across a run boundary, so a token never spans a word and the following space. That keeps the vocabulary from filling with fragments like `e (`.

### Byte-level BPE

`ByteBPETokenizer.train` starts from 256 byte tokens plus five specials (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|tool_call|>`, `<|tool_result|>`), so merge IDs start at 261. Each round counts every adjacent pair across all runs, weighted by how often the run appears, and merges the most frequent pair. Ties break on the pair value, so training is deterministic. Training stops at the requested vocabulary size or when the best pair appears fewer than `min_frequency` times.

Encoding replays merges by rank. For each run, the encoder finds the adjacent pair with the lowest merge rank, merges it, and repeats until no known pair is left. That is the same order training produced, which is what makes encoding match training.

Because the base alphabet is bytes, there is no unknown token. Any string, including emoji and a NUL byte, round-trips. The character tokenizer needs `<|unk|>` for characters it never saw.

On Day 4, `chunk_cache` memoizes the encoding of each run. TinyStories repeats the same words millions of times, so the cache made encoding 6 times faster.

### Bits per byte, not perplexity

A character model and a BPE model predict different units, so their losses are not comparable. `evaluate` in `train.py` sums the negative log-likelihood in nats over all target tokens, then divides by `ln 2` times the number of bytes those tokens cover. `token_bytes` gives each token's byte length, and specials count as zero bytes. The result is bits per byte, and it is comparable across any two tokenizers on the same text.

On Day 1, BPE scored 4.1497 bits per byte and the character tokenizer scored 4.9068, so BPE was 15.4% better at the same parameter budget.

### The training loop

`train_model` is a standard loop with a few deliberate choices.

- The learning rate warms up linearly, then decays on a cosine to `min_learning_rate`.
- AdamW uses betas 0.9 and 0.95. Weight decay applies only to matrices. Biases and norm weights, which are the 1-D parameters, get no decay.
- Gradients are clipped to `grad_clip`, which is 1.0.
- With `mixed_precision`, the loop runs under `torch.autocast` with a `GradScaler`. `autocast_dtype` picks bfloat16 on compute capability 8 and above, and float16 below. The T4 is compute capability 7.5, so it gets float16 and the scaler.
- All weights start from a normal distribution with standard deviation 0.02. The Day 1 notes record that the default initialization trained worse, and this fixed it.

A checkpoint stores the model, the optimizer, the step, the Python and torch RNG states, the batch sampler's generator state, the scaler state, and the three hashes. `save_checkpoint` writes to a `.tmp` file and renames it, so a crash mid-write leaves the old checkpoint intact. Day 1 verified that a run stopped and resumed produces the same weights as a run that never stopped.

The overfit test trains on a single block until bits per byte reaches 0.6338. If a model cannot memorize one block, something in the loop is broken, so this test runs before any real training.

## The decoder in `model.py`

`DecoderConfig` describes every architecture the project trains or loads. Each variant is a field with a default that reproduces the Day 1 baseline, so one class covers the 541,952-parameter baseline and Qwen3-0.6B.

| Field | Choices | Default |
| --- | --- | --- |
| `position` | `learned`, `sinusoidal`, `rope` | `learned` |
| `norm` | `layernorm`, `rmsnorm` | `layernorm` |
| `feed_forward` | `gelu`, `swiglu` | `gelu` |
| `attention` | `naive`, `sdpa`, `mla` | `naive` |
| `residual` | `pre`, `post` | `pre` |
| `kv_heads` | 0 means one per query head | 0 |
| `rope_split`, `qk_norm`, `head_dim`, `ff_hidden`, `rope_base` | added on Day 6 for Qwen | off |

`validate` rejects bad combinations before the model allocates anything. For example, RoPE needs an even head size, and MLA needs `position = "rope"`.

### RMSNorm

`RMSNorm` divides by the root mean square of the features and multiplies by a learned weight. It drops LayerNorm's mean subtraction and bias. The computation runs in float32 and casts back, because a sum of squares in float16 overflows easily.

### RoPE in two layouts

`rope_tables` builds one angle per position per channel pair, `position / scale * base^(-2i/d)`. `apply_rope` rotates query and key vectors by those angles, so the dot product between a query at position m and a key at position n depends only on m minus n.

There are two ways to pair channels, and they are not interchangeable.

- The adjacent layout rotates channels (0, 1), (2, 3), and so on. The original RoFormer paper uses it, and octlm's own models use it.
- The split-half layout rotates channel i with channel i + d/2. Qwen and Llama use it. `rope_split=True` selects it.

A checkpoint trained with one layout gives wrong logits under the other. Day 6 needed this flag to match Qwen.

`rope_scale` divides positions, which is position interpolation. Day 2 found that interpolation helped only past 4 times the training length.

### Attention paths

`CausalSelfAttention` has three ways to compute attention.

- `naive` builds the full score matrix, masks it, and applies softmax. It exists to show what the other paths compute.
- `sdpa` calls `F.scaled_dot_product_attention`. With no mask, it passes `is_causal=True`, which lets PyTorch pick the FlashAttention kernel. `_mask_for` returns `None` for plain causal attention for exactly this reason. An explicit mask forces a slower kernel on CUDA.
- `mla` is multi-head latent attention, built on Day 3 and never trained.

Grouped-query attention sets `kv_heads` below `n_heads`. Several query heads then share one key head and one value head. The naive path repeats keys with `repeat_interleave`, and the SDPA path passes `enable_gqa`. GQA does not save much compute. It shrinks the KV cache. `kv_heads = 1` is multi-query attention.

`kv_cache_bytes` computes the cache size as `2 * kv_heads * head_size * bytes * layers * length`. Day 5 and Day 6 assert that the real cache tensors match this formula byte for byte.

### SwiGLU

`FeedForward` with `swiglu` computes `down(silu(gate(x)) * up(x))`. It has three matrices instead of two. To keep the parameter count equal to the GELU block, `hidden_size` shrinks the hidden width to 2/3 of `4 * d_model` and rounds it to a multiple of 8. Qwen sets `ff_hidden` directly and skips this rule.

### The block and the model

`TransformerBlock` applies pre-norm by default, `x + attention(norm(x))`, then `x + feed_forward(norm(x))`. Post-norm applies the norm after the residual add. Pre-norm keeps an unnormalized residual path from input to output, which is why deep models train stably with it.

`Decoder` ties `lm_head.weight` to `token_embedding.weight`, so the input and output embeddings are one matrix.

### The KV cache

`forward_cached` runs the model on new tokens only and returns updated keys and values for each layer. On the first call it uses `is_causal=True`. On later calls with one token, no mask is needed, because a single new token may attend to everything before it. When several new tokens follow a cache, the code builds a rectangular mask so that each new token sees the cache and the new tokens up to itself.

RoPE tables are built for the full length and sliced from `past`, so cached keys keep the rotation of their original positions.

`generate_cached` prefills the prompt, then feeds one token per step. When the cache fills the context window, it drops the cache and re-prefills the last `context_length` tokens.

### Sampling

`sampling_distribution` applies top-k by masking logits below the k-th value, divides by temperature, and applies softmax. Top-p sorts the probabilities and zeroes each token whose preceding cumulative mass already reaches `top_p`. Because the test uses the mass before the token, the most likely token always survives. The kept mass is renormalized. Temperature 0 means argmax.

## Day 2: which modern changes pay off at small scale

Day 2 built a 7 MB corpus of public-domain Gutenberg books and Python sources (`corpus.py`), then trained eight variants on three seeds each for 400 steps at 3.3M parameters. The variants were `baseline`, `rmsnorm`, `swiglu`, `post-norm`, `gqa-4`, `gqa-2`, `mqa-1`, and `modern`, which combines RoPE, RMSNorm, SwiGLU, and two KV heads.

The results are a lesson in noise.

- SwiGLU was the only change clearly outside the noise. It improved bits per byte by 0.082, against a seed spread of 0.043.
- `modern` scored 2.8045, the best mean, but its gap sat inside the seed spread.
- Post-norm was worse and was reverted.
- GQA with two KV heads cut the cache from 16 MiB to 4 MiB with no measurable quality loss, so it stayed.
- RoPE beat sinusoidal positions.

Day 2 also measured attention itself. At 8K tokens, the flash kernel was 10.5 times faster than the math kernel and used 84 times less memory. `tiled_attention` in `day2.py` is a readable version of what the flash kernel does. It walks over key blocks, keeps a running maximum and a running sum for each query row, and rescales the partial output whenever the maximum grows. That online softmax never materializes the full score matrix, which is where the memory saving comes from.

## Day 3: built behind flags, never run

Day 3 added four features, each behind a flag that defaults to off.

- `mtp_depth` adds multi-token prediction heads. Each extra depth gets its own linear adapter before the tied unembedding, because two heads that share the trunk state and the unembedding would compute identical logits.
- `attention_window` and `attention_stride` build a sliding-window mask with optional strided global columns.
- `kv_compress_block` mean-pools keys and values outside the window into one entry per block, and rotates each pooled key at its block's midpoint position.
- `attention = "mla"` caches a low-rank latent plus a small shared RoPE key instead of full heads.

Then the plan changed on 2026-09-23. The models had seen about 0.25 tokens per parameter, against the Chinchilla rule of thumb of about 20. Comparing attention variants on undertrained models measures noise. The goal moved from small-model ablations to a properly trained 20M-class model, then to Qwen with a tool loop. The flags stayed in the code, validated but unmeasured, except MTP, which Day 5 tested.

## Days 4 and 5: one model trained properly

### Day 4: TinyStories

Day 4 trained on TinyStories with an 8,192-token BPE vocabulary. The encoded dataset holds 966M tokens, stored as a flat binary file. `TokenStream` samples random 513-token windows from it.

The model in `configs/day4.toml` has 8 layers, `d_model` 512, 8 query heads, 2 KV heads, RoPE, RMSNorm, and SwiGLU. That is 26,255,872 parameters. It trained for 24,000 steps at batch 32 and context 512, which is 393M tokens, on a Kaggle T4 in 14,733 seconds. Validation loss reached 0.7561, or 0.4839 bits per byte.

float16 ran 1.88 times faster than float32. The T4 has no bfloat16 hardware, so bfloat16 was emulated and slow. The notes keep a commit named "bfloat16 patched" for this reason.

### Day 5: is the modern stack better, for real this time

Day 5 retrained the baseline and the modern stack on three seeds each at 98.3M tokens. Modern scored 0.5539 bits per byte and baseline scored 0.5877. That gap is 6.8 times the 0.0050 seed spread, so this time the win is real. Modern was also 2.2 times slower per step, and the notes suspect that GQA falls back to the math kernel on the T4.

Three more results came out of Day 5.

- Multi-token prediction at depth 2 made the main head worse by 0.0188 bits per byte. The depth-2 head predicted the token after next correctly 73% of the time. MTP was reverted.
- The KV cache made generation 10.6% to 15.8% faster, and greedy output was identical to uncached generation.
- int8 weight-only quantization made the model 41.7% smaller at a cost of 0.000025 bits per byte, and 20% slower.

`Int8Linear` in `day5.py` stores one scale per output row, `max(|w|) / 127`, and the rounded int8 weights. Its forward pass converts the weights back to float16 and multiplies by the scale before every matmul. That conversion is why it is slower. There is no int8 matmul kernel in the path, so the saving is memory, not speed.

## Day 6: loading Qwen3-0.6B without `transformers`

Day 6 loads Qwen3-0.6B into octlm's own `Decoder`. The snapshot is pinned to revision `c1899de`. It has 596,049,920 parameters in 311 BF16 tensors.

### What had to change in the model

Qwen differs from octlm's models in four ways, and each became a config field.

- `head_dim` is 128. Qwen has `d_model` 1024 and 16 query heads, so the attention width is 2,048 and does not equal `d_model`.
- RoPE uses the split-half layout with base 1,000,000.
- `qk_norm` applies RMSNorm to each query and key head before RoPE.
- `ff_hidden` sets the SwiGLU width directly.

`qwen_config` checks that every Qwen setting it does not support, such as sliding window or RoPE scaling, has the expected value. It fails instead of loading a model it would run wrong.

### Reading safetensors by hand

`safetensors` and `read_header` in `day6.py` parse the file format directly. The first 8 bytes are a little-endian header length. The header is JSON that maps tensor names to dtype, shape, and byte offsets. The loader rejects duplicate JSON keys, checks that each tensor's byte count matches its shape, and checks that the offsets cover the payload with no gaps or overlaps.

`load_qwen` builds the model on the `meta` device, so no memory is allocated, then calls `to_empty` on the target device and copies each tensor in. `weight_names` maps Qwen names such as `model.layers.3.self_attn.q_proj.weight` to octlm names such as `blocks.3.attention.query.weight`. The loader re-ties the embedding and the output head after `to_empty`, because `to_empty` breaks the tie.

### Parity checks

Day 6 compares octlm's output with Hugging Face's reference at three levels.

1. Tokenizer IDs match on four test strings, which include a NUL byte, emoji with a skin-tone modifier, a combining accent, and literal `<|im_end|>` text.
2. The chat template renders the same text, with and without tools and with thinking on and off.
3. Logits match within 1e-3, both from a full forward pass and from a forward pass split across the KV cache. The worst error was 1.0e-4 on CPU and 2.65e-4 on the T4.

`QwenTokenizer` keeps two encoders. `native` parses special tokens and applies Qwen's NFC normalizer, which is right for the rendered chat template. `literal` treats special-token strings as ordinary text and turns the normalizer off, so file content that contains `<|im_end|>` or a decomposed accent survives unchanged. The chat template runs in Jinja's `ImmutableSandboxedEnvironment`, because the template is code that ships with the model download.

On the T4 in float16, octlm decodes 24 to 25 tokens per second, 3% to 6% slower than the reference. Generation stops on `<|im_end|>`, token 151645.

## Day 7: Qwen as a coding agent

### The tools

`harness.py` gives the model five tools, described to it in the JSON schema format that Qwen's chat template expects.

| Tool | Arguments | What it does |
| --- | --- | --- |
| `read_file` | `path` | Returns the file's text |
| `list_files` | `path`, optional | Lists files recursively, skipping `__pycache__` |
| `grep` | `pattern`, optional `path` | Searches lines with a Python regex |
| `write_file` | `path`, `content` | Overwrites the whole file |
| `run_tests` | none | Runs `unittest discover` with a 30-second timeout |

`resolve` rejects any path that leaves the sandbox root. `clip` truncates output at 4,000 characters. `test_status` starts the test process in a new session and kills the whole process group on timeout, so a test that forks cannot outlive the run.

### The agent loop

`run_task` repeats up to 8 turns.

1. Render the message list with the chat template and the tool list.
2. Generate up to 512 tokens, stopping on `<|im_end|>`.
3. Parse every `<tool_call>...</tool_call>` block in the reply.
4. If the reply has no tool call, treat it as the final answer and stop.
5. Otherwise, run each call and append its result as a `tool` message.

`validate_call` checks each block on its own. A block must be a JSON object with exactly `name` and `arguments`, the name must be a known tool, and the arguments must match the schema. A malformed call becomes an error message to the model instead of ending the run. An unclosed `<tool_call>` still parses, because a reply truncated at 512 tokens often ends mid-call.

A tool result that contains a reserved chat-token string is replaced by an error. Otherwise a file could inject `<|im_start|>assistant` into the conversation.

### Prefix cache reuse

Each turn re-renders the whole conversation, and the new prompt shares a long prefix with the previous one. `generate_turn` finds the common prefix with the previous turn's token IDs, slices each layer's cache to that length, and prefills only the new suffix. It keeps at most `len(prompt) - 1` tokens so that at least one token runs through the model and produces logits. The saved IDs exclude the final stop token, because that token was sampled but never fed through the cache.

### Tasks and checks

`fixtures/day7/repo` is a small `shop` package with tests. `tasks.json` holds 40 tasks of four kinds.

| Kind | Count | Pass condition |
| --- | ---: | --- |
| `answer` | 14 | The final answer contains the expected string |
| `file` | 9 | A file matches a regex and keeps listed lines |
| `tests` | 9 | The visible test suite passes |
| `hidden` | 8 | A hidden test file, copied in after the run, passes |

The `hidden` kind follows SWE-bench. The model never sees the test that grades it. `tests_pass` also checks that every visible test file is byte-identical to the original, so a model cannot pass by deleting or editing tests.

`validate` replays each task's reference solution and checks that the task fails before it and passes after it.

The first version of the checks gave three wrong passes, found by reading transcripts. The `answer` check was a substring test, so "123" passed `lamp-stock`, whose answer is "12". On `add-customer`, the model rewrote `data/customers.csv` with only the header and the new row, deleting seven customers, and the `file` check only looked for the new line. Task set v2 fixed both. `answer_matches` now requires the answer to stand as a whole token, and `file` checks gained a `keep` list of original lines that must survive.

### pass^k

`pass_hat` computes pass^k as tau-bench defines it. For each task with c successes in n trials, the chance that k random trials all succeed is `C(c, k) / C(n, k)`, and pass^k is the mean over tasks. pass^1 is the plain success rate. pass^3 over 3 seeds counts only tasks the model solved every time, so it rewards consistency.

### The baseline

The stock model scored pass^1 0.025 with a seed standard deviation of 0.025, and pass^3 0. Only 33.3% of its tool calls were valid. In 110 of 120 runs it answered without calling a tool. The model can use tools in principle, but at 0.6B parameters it does not reach for them.

## Day 8: LoRA fine-tuning on scripted traces

### LoRA

`LoRALinear` wraps a frozen `nn.Linear` and adds `x @ A.T @ B.T * (alpha / r)`. A starts from Kaiming-uniform noise and B starts at zero. The product BA is therefore exactly zero at step 0, and the adapted model computes the same logits as the base. `step_zero` checks that the difference is exactly 0, not merely small.

Rank 16 and alpha 32 apply to all seven projections in every layer, `query`, `key`, `value`, `output`, `gate`, `up`, and `down`. That is 10,092,544 trainable parameters, 1.7% of the model. Peak GPU memory during training was 7.9 GB.

### Traces from a scripted expert

There is no human demonstration data. Instead, `fixtures/day8` holds a second repository, a `library` package, with 74 tasks that each come with a reference solution. `trace` replays each solution's tool calls in a sandbox and records the messages an expert would have produced. It checks that each call round-trips through the parser and that the finished trace passes its own check. `traces` refuses to run if any training prompt equals an eval prompt.

`examples` turns each assistant message into one training example, the rendered conversation up to that point plus the assistant's reply and `<|im_end|>`. That gave 223 examples with 7,287 target tokens. The loss in `example_loss` covers only the assistant tokens. Everything before `start` is context.

Training runs 3 epochs at batch 8, learning rate 2e-4, and gradient clip 0.3. Each batch sums token losses and divides by the batch's total target tokens, so long and short examples count per token.

### Results

| Measure | Stock | SFT seed 0 | SFT seed 1 |
| --- | ---: | ---: | ---: |
| pass^1 | 0.025 | 0.375 | 0.467 |
| pass^3 | 0 | 0.350 | 0.450 |
| Valid-call rate | 0.333 | above 0.97 | above 0.97 |

Format was the big win. The model learned to call tools and to format calls correctly. Debugging did not transfer. `tests` tasks succeeded 3 times in 54 runs.

The traces are not byte-reproducible across runs, and T4 training is not bit-reproducible either. A retrain of one seed moved pass^1 by about 0.05.

### Merging and quantizing

`merge_lora` folds each adapter into its base weight, `W + B @ A * scale`, computed in float32 and cast to the base dtype. The planned gate required the merged logits to match the unmerged logits within 0.05. The real difference was 0.157, all from float16 rounding of the merged weight. The notes replaced the gate with top-1 agreement, which requires that the merged model picks the same most likely token at every position. It passed.

The merged model then went through `quantize_int8`. Projection weights shrank to 0.50 times their float16 size, and pass^1 stayed at 0.375. Decoding ran at 17.1 tokens per second, and the notes record that the adapter comparison is confounded by the merge.

## Day 9: GRPO, and why it took zero steps

### The algorithm

GRPO samples a group of rollouts for each task, scores each with a reward, and uses each rollout's reward minus the group mean as its advantage. There is no value network. octlm makes three choices that match recent variants.

- The advantage is `r - mean(r)`, without dividing by the group's standard deviation. Dr. GRPO argues that the division over-weights tasks that are almost always solved or almost never solved.
- Groups where every rollout gets the same reward have zero advantage and give no gradient. `fill_batch` drops them and keeps sampling, which is DAPO's dynamic sampling.
- There is no KL penalty, and each batch trains for one pass. One pass means the policy that sampled the rollouts is the policy being updated, so the importance ratio is 1 and clipping has nothing to clip.

`backward_group` weights each reply's summed log-probability by its advantage and divides by the total reply tokens in the batch. `reply_log_probs` recomputes log-probabilities with gradient checkpointing on each block, because full multi-turn rollouts do not fit in T4 memory otherwise. It divides logits by the sampling temperature so that the log-probabilities belong to the distribution that sampled the tokens.

The reward is 1 if the task's check passes and 0 otherwise. The pool in `fixtures/day8/grpo-tasks.json` holds 33 new tasks, 12 `answer`, 13 `tests`, and 8 `hidden`. `load_pool` rejects any prompt that appears in the eval set or the SFT set.

Settings are learning rate 1e-5, group size 6, 4 kept groups per step, at most 16 groups tried per step, 30 steps, and a 5-hour budget.

### The probe

Before training, `stage_probe` ran 4 samples per task with the retrained SFT seed-1 adapter.

| Task set | Tasks | Pass rate | Mixed tasks |
| --- | ---: | ---: | ---: |
| Day 8 SFT tasks | 12 | 0.813 | 1 |
| GRPO pool | 33 | 0.394 | 7 |

Only 7 pool tasks were mixed, meaning some samples passed and some failed. None of them was a `tests` task. Of the 13 `tests` tasks, 5 passed every time and 8 failed every time. A pass-or-fail reward cannot teach a skill the model never shows.

### The run

Step 1 tried 16 groups of 6 rollouts in 1,501 seconds and kept 3, one short of the 4 it needed. The loop hit its sparse stop, and no optimizer step ran. The saved adapter is bit-identical to its starting point. The held-out eval gave pass^1 0.517 before and after, so the exit check, which required a gain above 0.092, failed.

The probe predicted the failure. With per-task pass rate p, a group of 6 is mixed with probability `1 - p^6 - (1 - p)^6`. Averaged over the pool, that is 0.179, or 2.86 expected kept groups in 16 tries. The frozen settings needed 4. The stop condition checked the wrong quantity, a fifth of tasks mixed in groups of 4, when the batch rule needed a quarter of groups of 6. The time budget was also out of reach. One rollout took 15.6 seconds, and 30 steps would need about 17 hours.

The notes list three next experiments, none run. Size the batch from the probe, for example by keeping 2 groups per step. Train only on mixed tasks. Give partial credit on `tests` tasks, such as the fraction of hidden tests passed. Only partial credit gives a gradient on the bugs the model never fixes, so it is the one that targets the skill Day 9 set out to improve.

## What the project shows

Read as a whole, octlm makes four claims, and the notes back each with a number.

- Small-scale ablations mostly measure noise. On Day 2 only SwiGLU cleared the seed spread. On Day 5, with 98.3M tokens per run, the full modern stack cleared it by a factor of 6.8.
- Inference work is measurable and checkable. The KV cache, int8, and the Qwen loader each come with an exactness check, either identical greedy output, a cache size equal to its formula, or logits within 1e-3 of the reference.
- For a small agent model, format is the cheap part. 223 scripted examples raised the valid-call rate from 0.333 to above 0.97 and pass^1 from 0.025 to 0.467. Debugging did not move.
- RL needs reward variance before it needs compute. A cheap probe of per-task pass rates predicts whether GRPO will get any gradient at all. Day 9 ran the probe and then ignored what it said.

## Questions an interviewer is likely to ask

- **Why bits per byte?** It normalizes loss by bytes instead of tokens, so tokenizers with different vocabularies compare fairly.
- **Why does SwiGLU use a 2/3 hidden width?** It has three matrices instead of two. Shrinking the width keeps the parameter count equal to the GELU block, so the comparison tests the gate, not the size.
- **What does GQA save?** KV cache memory and bandwidth during decoding. On Day 2, two KV heads cut the cache from 16 MiB to 4 MiB.
- **Why pass `is_causal` instead of a mask?** On CUDA, an explicit mask rules out the flash kernel.
- **Why does LoRA initialize B to zero?** So the adapted model equals the base model at step 0, and training starts from the base model's behavior.
- **Why did the merge gate fail?** float16 cannot represent `W + BA` exactly. The error of 0.157 was rounding, and top-1 agreement is the check that matters for generation.
- **Why no KL term in GRPO?** With one pass per batch the policy cannot drift from the sampling policy within a step, and recent variants such as DAPO drop the KL term on verifiable rewards.
- **Why did GRPO not train?** Most groups had identical rewards, so they carried no advantage. The batch rule could not fill, and the probe had already shown it would not.
- **What would you do next?** Partial-credit rewards on `tests` tasks, because they are the only change that gives a gradient on bugs the model never fixes.
