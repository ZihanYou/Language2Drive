# Leaderboard submissions

The project page lists manuscript baselines and reviewed external results. Submit community evaluations through a repository issue using the benchmark-result template; maintainers review the artifacts before adding a row. There is no automatic upload from the SDK. Accepted rows are written to the [README leaderboard](../README.md#main-results--leaderboard), the [dataset card](../huggingface/README.md), and [`data/results.json`](data/results.json), which the project page renders.

## Training data policy

**Models may use any training data except Language2Drive test examples.** Training-free checkpoints and models trained or fine-tuned on non-test data are welcome. The published manuscript baselines use the training-free protocol; community submissions specify their own training regime in the submission form.

The [submission builder](submit.html) prepares a JSON/Markdown packet locally in your browser. It checks required fields, numeric native metrics, HTTPS evidence links, and `completed + failed + missing = scheduled`. Download the packet and open the prefilled GitHub issue to review and submit it. Long packets are attached to the issue rather than truncated into a URL. Saved JSON packets can be imported to continue editing. Editing a field invalidates the prepared draft until you validate again.

Include model name, immutable checkpoint/adapter revisions, track and release, scorer profile, split, wording set, model/evaluator seeds, camera rig, rectification, frame conversion, controller and scheduled inventory. Attach or link native score JSON, consolidated summary, coverage and failure reports, prediction/trace hashes and reproduction commands. Do not attach credentials or licensed raw data.

RealSim submissions require real ASL receipts, exact scene/start/seed binding, verified driver/runtime identity and paired non-language input equivalence. CARLA summaries require the relevant additional PSM diagnostic evaluation. Historical NAVSIM results and corrected-scoring results are separate tables. Strict closed-loop success and open-loop exclusive semantic success must retain their native labels.

Failed or missing scheduled executions remain in the denominator. A custom adapter/controller is a distinct system configuration. Do not pool scores across tracks, count toy fixtures as evaluated scenes or claim a paper reproduction from an interface test.

## Accepted external results

Reviewed rows stay inside the scorer profile they were measured with. The rows below are subsequent evaluations on Language2Drive, not manuscript baselines. The project page marks them Later test.

- **CARE-Drive Eq. (36) Step 99** — nuScenes `nuscenes-paper-1.0`, release `nuscenes-test-v1.0.0`, held-out 60 PCUs, canonical wording, seed 0, evaluator `d6ca4eae429ad159dd24a7e3963ad5d85d97b676`. Unified A0 → C3 → D1 inference, fine-tuned for 99 steps on NAVSIM v1 navtrain only, with no Language2Drive test examples. The terminal checkpoint was fixed before held-out inference. Headline means at two decimals: SemSISR 25.83, SemCFPS 1.67, SCS 42.22, PCS 8.75, SRG 45.26, NBD 9.07. Paired success 1/60 (1/17 lane-change/keep, 0/43 scoped speed). Coverage: 120/120 canonical arms, 720/720 held-out arms, 900/900 release predictions, 0 failed and 0 missing. [Issue #2](https://github.com/ZihanYou/Language2Drive/issues/2). Checkpoint SHA-256 `747e6783db7e89c6c01b9b0bc6b72c39353b21db8b63b9474456a2ae54470ca7`. Adapter SHA-256 `ebaa0429ed2191995dc4c3b431f8a25ef988dd27eb455e4ab3be49fb45e39022`. Archived predictions SHA-256 `39b8c789af25579e0599c74e736b4e9e18a359367279d3b15e27d72dccdcb278`.
- **SuperGlance** — NAVSIM, 38 PCUs, four wordings, transcribed from [arXiv:2611.19138v2](https://arxiv.org/abs/2611.19138) and not recomputed here. The final model is trained with instruction rows on non-evaluation scenes. Earlier-scorer check: SemSISR 26.3, SemCFPS 0.0, SCS 27.6, PCS 23.6. Corrected-scorer Table 7 is a separate profile and also lists the five manuscript VLAs rescored at one decimal. The final checkpoint there is SemSISR 40.5, SemCFPS 21.1, SCS 65.0, PCS 56.5.
