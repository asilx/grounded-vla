# Changelog

## Unreleased — multi-seed graph benchmark

- Add `grounded-vla-benchmark-pick-place` to run matched graph conditions for
  each requested seed and scenario, then replay every started attempt.
- Add an opt-in `grounded-vla-serve --graph-benchmark` mode that shares the
  loaded checkpoint and gives each connection an independent Gaussian noise
  stream. Existing fixed-mode servers keep their previous defaults.

## Unreleased — paired graph comparison

- Add `grounded-vla-evaluate-pick-place --compare-graph` to replay measurements
  and compare matched graph-enabled and graph-disabled attempts. Report each
  outcome pair and explain exclusions while retaining every attempt in totals.
- Record execution budgets, disturbance schedules, critic settings, denoising
  parameters and checkpoint digests for reproducible comparisons.

## Unreleased — graph ablation reporting

- Record the policy server's `--disable-graph` setting in the Isaac rollout and
  pick/place diagnostics. A server that masks graph nodes can still require
  graph input. Older servers leave the setting unknown.

## Unreleased — first pick/place policy proposal

- Add `grounded-vla-pick-place --check-policy` to send one grounded observation
  to the policy server and check the resume hold and first proposed target
  without applying either. Save diagnostics separately in `policy-check.json`.
- Share joint and action guard checks with execution. Rejected targets now
  identify the affected joint and the violated limit.

## Unreleased — policy commands and recorded graphs

- Validate real, finite state and action values before sending policy requests,
  applying joint targets or recording demonstrations. Reject boolean flags,
  quoted numbers and complex values before conversion to float32.
- Check graph dimensions before padding each episode so NumPy cannot silently
  replicate a single node or edge across the graph.
- Save the source graph schema ID in new episodes and check it during policy
  and conditioned critic training. Older recordings without an ID still load.

## Unreleased — interrupted pick/place runs

- Publish an incomplete rollout result before Isaac starts and replace it
  atomically on completion or a handled error.
- Include unfinished attempts in the overall and per-group `incomplete_runs`
  counts and in the success-rate denominator. Raw replay skips their partial logs.

## Unreleased — pick/place measurement audit

- Reject boolean contact flags and numeric strings in raw physical measurements.
- Resolve linked result files before locating their recordings. Assign verified
  source groups from the audited measurements and retain failed audits under an unknown source.

## Unreleased — pick/place scene check

- Add `grounded-vla-pick-place --check-scene` to inspect the initial measured
  scene before connecting a policy. The command writes a separate diagnostic
  with joint positions, TCP geometry, contact forces and any startup error.
- Check the measured joint limits during scene inspection and executor resume.
  A failing scene check retains the observation and reports the joint and its limits.
- Require exactly one cargo position and a three-coordinate gripper origin
  before computing the TCP position from native scene measurements.

## Unreleased — trustworthy pick/place evidence and replay

- Revoke placement eligibility after inconclusive contact or relative slip;
  require a newly confirmed grasp before a later release can succeed.
- Validate the initial support state and measurement provenance, and align
  grasp confirmation after sampling gaps between grounding and evaluation.
- Fix NumPy contact booleans breaking JSON artifact persistence on completed
  runs. Record measurement byte digests and sample counts in run summaries.
- Add `--verify-measurements` to replay raw records without PyTorch or Isaac,
  retain missing/corrupt recordings as failed attempts, and report groups by
  scenario and measurement source. Identify the revised scoring protocol as v2.
- Make the full CPU suite run from a clean checkout by importing archived
  experiment sources directly through pytest's configured Python path.
- Validation: 237 CPU tests passed, four OpenPI-dependent tests skipped;
  native Isaac GPU execution and trained-policy performance remain unvalidated.

## Unreleased — grounded Isaac pick/place application

- Add typed Isaac scene/contact measurements, causal grasp/release evidence and
  task graphs, bounded pick/place/regrasp selection and measured inspection holds.
- Add observed-contact exemptions for pick geometry dependencies and journal the
  supporting evidence; keep ordinary dependencies and legacy rollouts compatible.
- Add native task CLI, scene/config examples, optional conditioned critic recording
  and raw-measurement scoring with all-attempt aggregation.
- Add CPU regression and composed task tests. Native Isaac GPU execution and
  pretrained-policy task performance remain unvalidated for this addition.

## Unreleased — isaac-trl-tests
- Add belief-aware native chunk execution with declared dependency checks,
  evidence-linked cancellation journals, observed-effect verification, bounded
  recovery and scene-preserving simulator resume.
- Add optional contract/state/graph conditioning to temporal ViT training and
  inference, versioned checkpoints, causal recording and task-bounded windows.
- Add a runnable CPU control-flow example, integration documentation and
  behavioral/gradient/data compatibility tests.
- Make three legacy experiment tests portable outside the original Runpod path.

## Unreleased — Isaac Sim and temporal ViT

- Update `Dockerfile.train` with paired torchvision, ViT checks, and a model cache.
- Add an official Isaac Sim 6.0.1 container, transport-only dependencies,
  `.dockerignore`, and two-container training/serving/rollout instructions.
- Add a CPU build check for real openpi MessagePack arrays and temporal ViT;
  actual Docker builds and native GPU execution still need a Docker/GPU host.

- Base: GitHub `pi0-integration` at `13f6d9129c05da8730700554f27eaf1377f51e39`.
- Add a lazy-import Isaac Sim RGB/articulation backend, strict canonical π0
  metadata handshake, bounded action-prefix execution, and causal NPZ recording.
- Add a torchvision ViT-B/16 encoder and causal temporal critic, supervised
  episode-split training, offline checkpoint loading, and pause-before-callback events.
- Add scene/critic configuration templates, CLI entry points, CPU tests, and CI.
  Native Isaac Sim execution remains unverified.
- Keep recording independent of PyTorch and expose state/graph dimensions in
  policy-server metadata. Existing LIBERO/DROID adapters and native π0 training remain available.

## 0.2.0 — 2026-09-18

- Integrate graph conditioning into actual openpi π0 action tokens in training and denoising.
- Add frozen-base flow-matching fine-tuning, causal episode preparation, train-only statistics, masked targets and graph ablations.
- Save adapter artifacts with identity checks and exact CPU optimizer/RNG/data-cursor resume.
- Restore native inference and serve graphs through the existing websocket client.
- Add checkpoint conversion, tokenizer setup, training Dockerfile, pinned dependencies and English training/data guides.
- Validate native algorithms with reduced constructor dimensions; full pretrained training and Docker build are not claimed tested.

