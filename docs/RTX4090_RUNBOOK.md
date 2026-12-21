# Running the training on the RTX 4090

Written for the machine this project actually trains on: Ubuntu 24.04 under
WSL2, one RTX 4090 with 24 GB (about 22.3 GiB free), 62 GiB of RAM, 32 logical
processors, Python 3.12.3, reached over Remote Desktop with no SSH.

Two consequences of that last point shape everything below. There is no SSH, so
nothing can be driven from another machine: every command is typed in a
terminal on the GPU machine itself. And a Remote Desktop session can drop,
which would kill a training run attached to it, so the long steps are started
under `tmux`.

## 0. Where things go

Large files belong on the D: drive, which has the room; the virtual
environment does not. A venv is tens of thousands of small files, and under
WSL2 every file on `/mnt/d` crosses the Windows filesystem boundary, which
makes installs and imports slow enough to notice. Keep the venv on the Linux
filesystem and put only caches, weights, checkpoints and results on D:.

```bash
# Choose a writable location with sufficient space (a mounted drive is fine).
export BOUSSOLE_DATA="$HOME/boussole-data"
mkdir -p "$BOUSSOLE_DATA"/{cache,models,checkpoints,results}
export HF_HOME="$BOUSSOLE_DATA/cache/huggingface"
export PIP_CACHE_DIR="$BOUSSOLE_DATA/cache/pip"
export TORCH_HOME="$BOUSSOLE_DATA/cache/torch"

mkdir -p ~/work && cd ~/work
```

## 1. Clone

The repository is public, so this needs no GitHub authentication and no
credentials on the university machine.

```bash
cd ~/work
git clone https://github.com/kabNath/boussole-assistant-ventes.git
cd boussole-assistant-ventes
git log --oneline -1          # expect the release commit
git tag --list                # inspect tags available in the clone
```

Point `runs/` at the D: drive before anything writes to it. The training
configs write adapters and checkpoints under `runs/`, relative to the
repository root, so one symlink puts every one of them on D: without editing
a config:

```bash
ln -s "$BOUSSOLE_DATA/results" runs
ls -ld runs                   # inspect the results link
```

## 2. Preflight

Read-only. It needs no sudo, changes nothing, and refuses rather than guessing
when the machine cannot support a step.

```bash
bash gpu/preflight.sh
```

Expect it to report the driver, CUDA, free VRAM, RAM and disk. It has been run
on a machine with no GPU, where it correctly refused; this is the first time it
runs where a GPU is present, so read its output rather than assuming it passes.

## 3. Bootstrap

Creates the virtual environment, installs the pinned stack, resolves and pins
the model revision into `gpu/models.lock.json`, downloads the weights, builds
and audits the datasets, and runs the reward tests. This is the first step
that reaches the network and the first that touches Hugging Face.

```bash
export BOUSSOLE_VENV=$HOME/work/boussole-venv      # Linux filesystem, not /mnt/d
export BOUSSOLE_RUNS="$BOUSSOLE_DATA/results"
export CUDA_TAG=cu124                              # matches the installed driver
export MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct         # Apache-2.0

bash gpu/bootstrap.sh 2>&1 | tee "$BOUSSOLE_RUNS/bootstrap.log"
```

Weights land under `HF_HOME`, which is already on D:. Check at the end:

```bash
cat gpu/models.lock.json       # the pinned revision, not a floating tag
du -sh "$HF_HOME"              # the downloaded weights
```

## 4. Baselines, before any fine-tuning

A fine-tuned model is only interesting against a baseline, and the baseline has
to be measured on the same data with the same budget. Two of them:

```bash
source "$BOUSSOLE_VENV/bin/activate"

# The base instruct model, untrained, on the validation split.
python training/eval/evaluate.py --system hf_generator \
  --model-id Qwen/Qwen2.5-1.5B-Instruct --revision @lock \
  --split val --out runs/eval

# The 7B model already used by the application, if Ollama is on this machine.
ollama list | grep -q qwen2.5:7b && \
python training/eval/evaluate.py --system baseline-ollama \
  --ollama-model qwen2.5:7b --split val --out runs/eval
```

Then compare them against each other, which reports the observed discordant
counts and a confidence interval rather than a figure resting on an assumed
disagreement rate:

```bash
python training/eval/evaluate.py \
  --compare runs/eval/hf_generator.json runs/eval/baseline-ollama.json
```

**Use the validation split for every choice made along the way.** The test
split is touched once, by `eval_final`, at the end. Selecting a configuration
on the test split would turn the final number into a training metric.

## 5. GPU smoke test

Ten steps on the real GPU, to prove the machinery runs before spending an hour
on it. It is a test of the training code and not a result about any model.

```bash
bash gpu/smoke_test.sh 2>&1 | tee "$BOUSSOLE_RUNS/smoke.log"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

## 6. Training

Start these under `tmux` so a dropped Remote Desktop session does not kill
them. Detach with `Ctrl-b` then `d`; reattach with `tmux attach -t boussole`.

```bash
tmux new -s boussole
source "$BOUSSOLE_VENV/bin/activate"
cd ~/work/boussole-assistant-ventes
```

The whole sequence, which is VRAM-gated step by step and stops on a critical
failure:

```bash
bash gpu/run_pipeline.sh --list            # what will run, and what each needs
bash gpu/run_pipeline.sh --dry-run         # no training, just the plan
bash gpu/run_pipeline.sh                   # the real thing
```

Or step by step, which is what to do the first time, so that a cost is seen
before it is paid:

```bash
bash gpu/run_pipeline.sh --only sft_pilot   # one epoch: learnable, and at what cost
bash gpu/run_pipeline.sh --only eval_pilot
bash gpu/run_pipeline.sh --only sft_main
bash gpu/run_pipeline.sh --only eval_sft
bash gpu/run_pipeline.sh --only grpo
bash gpu/run_pipeline.sh --only eval_grpo
bash gpu/run_pipeline.sh --from eval_final  # the test split, once
```

Resume after an interruption:

```bash
bash gpu/run_pipeline.sh --from sft_main
```

### Measure what it really costs, rather than trusting the estimate

The VRAM figures in the scripts are estimates, and an estimate is not a
guarantee. Watch the real number during the first run:

```bash
# in a second pane: Ctrl-b then "
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv -l 5
```

If a step exceeds what the card has, lower the batch size or raise gradient
accumulation in `training/configs/*.yaml` rather than forcing the run.

## 7. Serving

```bash
bash gpu/export_models.sh                  # merge the adapter into servable weights
# then measure, rather than assert: P50/P95 latency, throughput, VRAM, tokens/s
```

Compare BF16 against whichever quantisation formats this card and this stack
actually support, and measure what each costs in accuracy on the validation
split. A quantisation that is faster and less accurate is a trade, not an
improvement, and the size of the trade is a measurement.

## 8. Bringing results back

```bash
bash gpu/collect_results.sh                # packs what should travel back
ls -la "$BOUSSOLE_RUNS/"
```

## What is not here

No step in this file has been executed on a GPU. The scripts have been
syntax-checked, `preflight.sh` has been run on a machine with no GPU where it
correctly refused, and every CPU-side component has been tested. The first run
of sections 3 onwards is the first run, and its output should be read rather
than assumed.
