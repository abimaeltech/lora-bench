# lora-bench

CPU-first PyTorch toolkit for **LoRA**, **rsLoRA**, and **DoRA**: wrap real `nn.Linear` layers, profile trainable parameters / memory / step throughput, merge adapters with linear or TIES-merging, and gate the merged model with a post-merge regression check.

Every path runs real PyTorch math on CPU. There is no CUDA requirement and no mocked profiler.

## Why this exists

Adapter experiments usually mix three questions:

1. What does this PEFT method cost on this rank?
2. What happens when two trained adapters are merged?
3. Did the merge regress loss, accuracy, or logits versus the source adapters?

`lora-bench` answers those questions with one package, one CLI, and deterministic CPU workloads.

## Architecture

```mermaid
flowchart LR
    Base["Base nn.Module"] --> Inject["inject_peft"]
    Inject --> LoRA["LoRALinear<br/>W + (α/r) BA"]
    Inject --> rsLoRA["RSLoRALinear<br/>W + (α/√r) BA"]
    Inject --> DoRA["DoRALinear<br/>m · colnorm(W + ΔV)"]
    LoRA --> Profile["CPU profiler"]
    rsLoRA --> Profile
    DoRA --> Profile
    LoRA --> Train["Adapter training"]
    rsLoRA --> Train
    DoRA --> Train
    Train --> Merge["Linear / TIES merge"]
    Merge --> Check["Regression check"]
    Profile --> Report["Table + JSON"]
    Check --> Report
```

See [docs/architecture.md](docs/architecture.md) for the adapter math, TIES steps, and regression criteria.

## Features

- **LoRA** `W + (α/r) BA`, **rsLoRA** `W + (α/√r) BA`, and **DoRA** with a trainable column-magnitude vector and column-normalized directional update
- Base-weight freezing, delta extraction, and weight merging back to plain `nn.Linear`
- CPU profiler: trainable parameter count and percentage, parameter/memory footprint, forward+backward step latency, tokens/sec
- **Linear merge** (weighted combination of adapter deltas) and **TIES-merging** (trim by density, elect sign by weighted sum, disjoint merge of sign-aligned parameters)
- Post-merge regression check on real validation batches: loss, accuracy, output drift, pass/fail against configurable tolerances
- CLI subcommands `profile`, `merge`, and `check-regression`, plus a typed Python API

## Installation

```bash
python3 -m pip install -e ".[dev]"
```

Requires Python 3.11+ and PyTorch 2.1+.

## CLI

```bash
lora-bench profile --methods lora,rslora,dora --ranks 4,8
lora-bench merge --method lora --rank 4 --strategy linear
lora-bench check-regression --strategy linear --loss-tolerance 0.15 --acc-tolerance 0.08
lora-bench profile --json
```

`check-regression` exits `0` on pass and `2` on fail.

## Python API

```python
from torch import nn
from lora_bench import LoRALinear, inject_peft, profile_methods, run_merge_workflow

layer = nn.Linear(16, 8)
adapter = LoRALinear(layer, rank=4, alpha=8)  # step-0 output matches the base layer

model = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 4))
inject_peft(model, method="dora", rank=4, alpha=8)

report = profile_methods(methods=("lora", "rslora", "dora"), ranks=(4, 8))
workflow = run_merge_workflow(method="lora", strategy="ties", density=0.5)
print(workflow.regression.passed)
```

## Captured CPU results

Measured in this environment on CPU with PyTorch 2.16.0+cpu. Parameter counts and footprints are deterministic. Latency and tokens/sec are live timings and move with CPU scheduling.

```text
$ lora-bench profile --methods lora,rslora,dora --ranks 4,8 --warmup 2 --steps 6
method  rank  trainable  trainable_%  param_KiB  train_KiB  latency_ms  tokens/s
------  ----  ---------  -----------  ---------  ---------  ----------  --------
lora    4     1792       6.73         104.00     7.00       8.348       29707.9
lora    8     3584       12.61        111.00     14.00      12.946      19156.2
rslora  4     1792       6.73         104.00     7.00       3.552       69821.0
rslora  8     3584       12.61        111.00     14.00      2.425       102272.3
dora    4     1984       7.40         104.75     7.75       21.240      11676.1
dora    8     3776       13.20        111.75     14.75      3.279       75623.0
```

DoRA stores an extra magnitude value per input feature, so rank-4 DoRA trains 1984 parameters versus 1792 for LoRA/rsLoRA.

```text
$ lora-bench check-regression --strategy linear --train-steps 40
model      loss      accuracy  drift_vs_base  drift_vs_adapter_mean
---------  --------  --------  -------------  ---------------------
base       1.417265  0.2266    0.000000       1.507174
adapter_a  0.901674  0.6484    1.537143       0.436309
adapter_b  1.060169  0.6016    1.601049       0.436309
merged     0.931837  0.6406    1.501523       0.181643

status: PASS
deltas: loss+0.030164  acc-0.007812  drift=0.181643
```

TIES with density `0.5` drops low-magnitude delta entries. On the same adapters the default loss tolerance flags the merge:

```text
$ lora-bench check-regression --strategy ties --density 0.5 --train-steps 40
...
merged     1.143798  0.6094    1.644664       0.456162
status: FAIL
  - merged loss 1.143798 exceeds best adapter loss 0.901674 by 0.242124 (tolerance 0.150000)
```

Verification on the same machine:

```text
$ python3 -m pytest -q
26 passed

$ ruff check .
All checks passed!

$ ruff format --check .
24 files already formatted
```

## Project structure

```text
src/lora_bench/
  layers.py       LoRA, rsLoRA, DoRA modules
  inject.py       wrap / freeze / extract deltas / merge weights
  profiler.py     CPU parameter, memory, latency, throughput
  merge.py        linear merge and TIES-merging
  regression.py   post-merge loss / accuracy / drift gate
  pipeline.py     train → merge → check workflow
  cli.py          lora-bench entrypoint
tests/            behavioral CPU tests
docs/architecture.md
```

## Development

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -q
ruff check .
ruff format --check .
```

## License

MIT. See [LICENSE](LICENSE).
