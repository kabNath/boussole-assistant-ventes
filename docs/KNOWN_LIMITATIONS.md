# Known limitations

What this release does not do, cannot do, or has not been shown to do. Read it
before deciding what to rely on.

## Not verified in this release

* The Docker and Kubernetes checks cover a local installation. GPU inference ran under Docker. The kind exercise used CPU scheduling. No production availability or cluster GPU performance was measured. [See the evidence](../deploy/STATUS.md).
* **The Windows setup script has never been executed.** PowerShell could not be
  installed in that environment. The script was reviewed instead, which found
  eight defects including one that would have aborted it on any machine without
  `gh`, and `tools/check_powershell.py` checks it statically on every CI run.
  That is not the same as having run it. The first run on a real machine should
  be watched.
* **The evaluation sets `cases_v2_*` have not been run.** 198 cases exist
  across dev (81), val (49) and test (68); running them needs a model and takes
  hours. The committed results below are from the earlier, smaller sets.

## The evaluation results say less than they appear to

Earlier application results were 38/38, 14/14 and 4/4 with `qwen2.5:7b`. Those are
small samples and a perfect score on a small sample is weak evidence.

With an exact McNemar paired test, 16 cases can only detect a difference
between two models of about 37 percentage points. At 68 cases the power to
detect a true 10-point difference is between 36% and 50%. The 150-200 case
design exists because of that, not because more cases are better in the
abstract. Until those are run, treat the current numbers as "nothing obviously
broken", not as a measurement of quality.

`docs/EVAL_PROTOCOL.md` has the full argument.

## The assistant

* **Answers take tens of seconds.** A 7B model on a CPU is slow. The median in
  the recorded run was 35 seconds. Identical questions are cached; different
  ones are not.
* **The model writes the SQL, so the SQL can be wrong.** Verification catches
  figures in the answer that the rows do not support; it cannot catch a query
  that answers a subtly different question from the one asked. Each answer
  shows its query so you can see which question was really answered.
* **Retrieval covers the three documents in `docs/`.** It is a demonstration of
  the mechanism, not a knowledge base.
* The dashboard can run on CPU. The adapter serving profile requests an NVIDIA GPU. The selected adapters are published separately on Hugging Face (see the root README); raw generations, checkpoints and runtime logs are not bundled here.
* The SQL checker cannot validate arbitrary intent. Review generated filters and joins. The [held-out adapter results](../results/2026-12-19-final/README.md) quantify the remaining errors.

## Shared mode is not authentication

`BOUSSOLE_MODE=shared` separates visitors from one another with a signed
cookie. There are no accounts, no passwords and no authorisation levels, and a
cookie owner is a browser rather than a person: clearing cookies loses the
conversations, and sharing a browser shares them. It is what a public
demonstration of synthetic data needs. **It is not a protection for
confidential data**, and no amount of configuration makes it one.

HTTP Basic authentication (`BOUSSOLE_PASSWORD`) protects the whole application
with one shared password. That is a gate, not an identity system.

## The data

* **The demonstration dataset is synthetic** and generated from a seed. Its
  figures are not a benchmark of anything.
* **The original dataset is not in this repository.** It was identified as the
  Kaggle `vinothkannaece/sales-dataset`, described by its author as synthetic,
  but that page states no licence, so this project has no confirmed right to
  republish the file. The consequence is concrete: the 14/16 held-out baseline
  was measured on it and cannot be re-derived from this repository alone. See
  `DATA_AND_PRIVACY.md`.
* **`profit` is derived**, from `unit_price`, `unit_cost` and `quantity`. It is
  an estimate, labelled as such throughout, and it is not accounting.

## Scale

Everything assumes a dataset that fits comfortably in SQLite on one machine,
with aggregate queries that return in milliseconds. The test dataset is 3,651
rows. Nothing here has been tried at a scale where that stops being true, and
the dashboard's design — a query per card, on every control change — would
need rethinking if it did.

## The online demonstration

The [current Hugging Face Space](https://huggingface.co/spaces/Nathan226/Boussole-Demo) runs the SQL model in the browser, not the full RAG or agentic stack. Browser smoke tests do not establish general accuracy or security. The [legacy offline dashboard](../deploy/demo/README.md) instead shows recorded exchanges from an earlier dataset; its figures do not necessarily match the synthetic dashboard.
