# Start here

Everything below runs as you. Nothing needs sudo, nothing touches the driver,
CUDA or any system service.

Only three things are not already decided, because only you know them:
the server address, your user, and whatever the university imposes.

---

## 1. Fill these in

Two shells are involved and they do not share variables: PowerShell on your
machine, bash on the server. So the values are set twice, once in each.

**In PowerShell, on Windows:**

```powershell
$GpuHost = ''            # e.g. gpu-server.example.edu
$GpuUser = ''            # your account there
$GpuDir  = '~/boussole'  # where it will live on the server
```

**In bash, once you are on the server (§3):**

```bash
export GPU_DIR=~/boussole
```

If the lab uses a jump host, put it in `~/.ssh/config` once and use the alias
as the host.

---

## 2. Send the package (from Windows PowerShell)

The parameter is `-ServerHost`, not `-Host`: `$Host` is a reserved automatic
variable in PowerShell and a parameter of that name cannot be bound.

```powershell
cd C:\Users\<you>\Desktop\boussole-assistant-ventes
.\deploy\windows\Send-ToGpu.ps1 -ServerHost $GpuHost -User $GpuUser -Dest $GpuDir
```

It builds the archive, prints its SHA256, copies it, and verifies the hash on
the other side. If it stops, it says which step failed.

Doing it by hand instead:

```powershell
tar -cvzf boussole-gpu.tar.gz training gpu deploy demo docs cli.py paths.py `
    server.py pipeline.py chatbot_core.py store.py sharing.py datasets.py `
    analytics.py rag.py semantic.py memory.py verify.py timewindow.py `
    answer_behaviour.py load_data.py ingest_docs.py run_evals.py pyproject.toml
Get-FileHash .\boussole-gpu.tar.gz -Algorithm SHA256
scp .\boussole-gpu.tar.gz "${GpuUser}@${GpuHost}:~/"
```

---

## 3. On the server

```bash
# from Windows:  ssh $GpuUser@$GpuHost
export GPU_DIR=~/boussole
mkdir -p $GPU_DIR && tar -xzf ~/boussole-gpu.tar.gz -C $GPU_DIR && cd $GPU_DIR
sha256sum ~/boussole-gpu.tar.gz        # compare with what Windows printed

bash gpu/preflight.sh
```

Read the preflight before going on.

* exit 0 — ready.
* exit 2 — it can run with something reduced; the warnings say what.
* exit 1 — it cannot. The failures say why.

The two that matter most: **free VRAM** (the card may be shared) and whether
**huggingface.co is reachable** (if not, the weights have to be staged by
hand; §7).

---

## 4. Install, once

```bash
CUDA_TAG=cu124 bash gpu/bootstrap.sh
```

Creates `.venv-gpu`, installs the stack, **pins the model revision** into
`gpu/models.lock.json`, downloads the weights, builds and audits the datasets,
and runs the reward tests. Idempotent: run it again any time.

If the driver is older than CUDA 12.4, use `CUDA_TAG=cu121`. `nvidia-smi`
prints the driver version at the top right.

---

## 5. Run it

```bash
bash gpu/run_pipeline.sh --list        # the 17 steps and where they stand
bash gpu/run_pipeline.sh --dry-run     # what would run, running nothing
bash gpu/run_pipeline.sh               # everything not already done
```

Long runs survive a dropped connection:

```bash
tmux new -s boussole
bash gpu/run_pipeline.sh 2>&1 | tee runs/pipeline.log
#   detach: Ctrl-b then d          reattach: tmux attach -t boussole
```

One step at a time, if you prefer:

```bash
bash gpu/smoke_test.sh               # ~2 min  -- does it run at all
bash gpu/train_sft.sh pilot          # ~20 min -- is it learnable
bash gpu/evaluate.sh sft --split val
bash gpu/train_sft.sh main           # hours
bash gpu/train_grpo.sh               # hours
bash gpu/evaluate.sh grpo --split test
```

**Do not run `--split test` before the end.** It is the independent split and
it is touched once, on the final policy. The pipeline does that at
`eval_final`.

---

## 6. Watch and resume

```bash
tail -f runs/logs/$(ls -t runs/logs | head -1)
watch -n5 nvidia-smi
cat runs/pipeline_state.json
```

After any interruption — a dropped link, a kill, a reboot — the same command
picks up where it stopped:

```bash
bash gpu/run_pipeline.sh
```

Every training step passes `--resume auto`, so it restarts from the newest
checkpoint: an interruption costs the time since the last save, not the run.

To redo a step that finished, run it alone:

```bash
bash gpu/run_pipeline.sh --only sft_main
bash gpu/run_pipeline.sh --from grpo    # that step and everything after
```

If a step reports **blocked**, the card did not have enough free memory. Check
with `nvidia-smi` and either wait, or lower `num_generations` and
`max_completion_length` in `training/configs/grpo_main.yaml` — generation is
what uses the memory, not the weights.

---

## 7. If the server cannot reach huggingface.co

Download on Windows, where it can, and carry the weights across:

```powershell
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir .\qwen2.5-1.5b
tar -czf qwen.tar.gz qwen2.5-1.5b
scp .\qwen.tar.gz "${GpuUser}@${GpuHost}:~/"
```

```bash
tar -xzf ~/qwen.tar.gz -C $GPU_DIR
export HF_HUB_OFFLINE=1
export MODEL_PATH=$GPU_DIR/qwen2.5-1.5b
# and write the commit you downloaded into gpu/models.lock.json by hand
```

---

## 8. Bring the results back

```bash
bash gpu/collect_results.sh            # adapters, metrics, evaluations, logs
```

It prints the archive, its SHA256 and the two commands to run next. Adapters
are megabytes; checkpoints are gigabytes and stay on the server unless you
pass `--with-checkpoints`.

```powershell
scp "${GpuUser}@${GpuHost}:~/boussole/boussole-gpu-results-*.tar.gz" .
# A wildcard can match more than one archive; name the newest explicitly.
$latest = Get-ChildItem .\boussole-gpu-results-*.tar.gz | Sort-Object LastWriteTime | Select-Object -Last 1
Get-FileHash $latest -Algorithm SHA256
.\deploy\windows\Integrate-GpuResults.ps1 -Archive $latest
```

The integration script verifies the hash, refuses to overwrite anything that
already exists, and writes a report of what it added.

---

## 9. Put a trained model into Boussole

```bash
bash gpu/export_models.sh grpo         # merges the adapter into real weights
```

If the server has llama.cpp it also writes a quantised GGUF. If not, it prints
the two commands to run where llama.cpp is. Then, on Windows:

```powershell
ollama create boussole-grpo -f .\runs\export\grpo\Modelfile
$env:OLLAMA_MODEL = "boussole-grpo"
.\deploy\windows\Start-Boussole.ps1 -Integration
```

`-Integration` asks the model real questions and requires the figure in each
answer to equal what SQL returns. That is the check that says whether the
trained model is actually better, and it is the same harness that measured the
baseline.

---

## What to look at first, tomorrow

1. `bash gpu/preflight.sh` — the one thing that decides everything after.
2. `bash gpu/run_pipeline.sh --dry-run` — the plan, with nothing executed.
3. `training/datasets/manifest.json` — what the model will be trained on.
4. `runs/eval/*.json` once anything has run — and remember the sample size:
   at 139 test items the smallest difference the statistics can detect is
   about 24 points. A smaller difference than that is not a result.
