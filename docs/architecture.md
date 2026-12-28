# Architecture

`lora-bench` is a small CPU library around three PEFT linears, a profiler, two merge strategies, and a regression gate.

## Adapter modules

Each adapter owns a frozen `nn.Linear` (`base_layer`) and trainable low-rank factors.

### LoRA

\[
W' = W + \frac{\alpha}{r} BA
\]

`A` has shape `(r, in_features)` and `B` has shape `(out_features, r)`. Initialization sets `B = 0`, so the adapted layer matches the base layer at step 0.

### rsLoRA

\[
W' = W + \frac{\alpha}{\sqrt{r}} BA
\]

The rank-stabilized scale keeps update magnitude from shrinking as `r` grows. Parameter count matches LoRA; only the scale changes.

### DoRA

DoRA decomposes the adapted map into magnitude and direction:

\[
V = W + \frac{\alpha}{r} BA, \qquad
W' = m \odot \frac{V}{\|V\|_c}
\]

`\|V\|_c` is the L2 norm of each **column** of `V` (the input-feature axis of a PyTorch `Linear` weight). The magnitude vector `m` has shape `(1, in_features)` and is initialized to the column norms of `W`, so DoRA also matches the base layer at step 0. The column norm is detached in the backward pass, following the DoRA paper.

## Injection and merging weights

`inject_peft` walks the module tree, replaces matching `nn.Linear` layers, and freezes every base parameter. `extract_adapter_deltas` returns `W' - W` for each adapted layer. `merge_peft_model` writes `W'` back into a dense `nn.Linear`.

## Profiler

The profiler clones a `TinyTokenModel`, injects one method/rank pair, and runs real AdamW forward+backward steps on a deterministic token batch. It records:

- trainable and total parameter counts
- parameter bytes (`numel * element_size`) for the full module and the trainable subset
- mean step latency
- tokens/sec over the measured window

## Adapter merging

Both mergers operate on extracted deltas (task vectors).

**Linear merge** is the weighted combination \(\sum_i w_i \Delta_i\) after normalizing `w`.

**TIES-merging**:

1. **Trim** each delta to the top `density` fraction of entries by magnitude.
2. **Elect** a sign per parameter from the weighted sum of trimmed deltas.
3. **Disjoint-merge** only the values whose sign matches the elected sign, using a weighted average of the aligned contributors.

The merged delta is added back to the frozen base weights.

## Regression check

The checker evaluates the dense base model, each merged adapter, and the merged model on the same deterministic validation split. It reports cross-entropy loss, accuracy, logit drift versus the base model, and logit drift versus the mean adapter logits.

The merge **passes** only when all of the following hold:

- merged loss \(\le\) best adapter loss \(+\) `loss_tolerance`
- merged accuracy \(\ge\) best adapter accuracy \(-\) `acc_tolerance`
- merged drift versus the adapter-mean logits \(\le\) `drift_tolerance`

Results are printed as a table or emitted as JSON. The CLI returns exit code 2 when the gate fails.
