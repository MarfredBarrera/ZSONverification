# CLAUDE.md (ZSONverification, formerly 3DAwareVerification)

## Project goal

**Cut false stops of off-the-shelf zero-shot ObjectNav planners with a verification gate.**
Whenever a planner believes it has found the target, the detection must first pass
`perception.Verifier` (selector `jev_sam3`: JEV-27B-VL judges whether the view is clear enough,
SAM3 decides); `insufficient` sends the agent closer, a rejection is a non-detection and the
agent keeps exploring. Wired into ApexNav, VLFM and StopWatch (`planners/`; ApexNav datasets in
`/ICONAS/users/marfred/apexnav_data`, replays and image tar in `/ICONAS/users/marfred/ApexNav`). The metric is
fewer false stops + false rejects (CLOSER attribution) at equal or better success.
Side study: **false-stop severity** (`nav/eval/fp_*`): are the false stops the gate removes
obvious and the remaining ones ambiguous? Measured with SigLIP relevancy (`fp_siglip`) and blind
LLM judges (`fp_llm_judge`, rubric `nav/eval/fp_llm_rubric.md`).

The SAM3D view-selection study, ViewActive and the Objaverse harness were removed on 2026-11-23
(git history; data in NAS `/ICONAS/users/marfred/3DAwareVerification/archives/zson_cleanup_2026-11-23.tar`).

Everything in the repo should serve this goal. Remove outdated code and data rather than keeping
parallel versions.

## Conventions

- **Margin** = true-category score - strongest wrong-category score. Higher is better.
- **Verdict status**: `correct` / `wrong` / `insufficient`; accepted iff `correct`.
- The JEV gate is frozen (`perception.jev.JEV_GATE`, in `outputs/apexnav_offline/reliability_2026-11-05`,
  reproduced from `sufficiency_2026-10-28` by `perception.test_perception.JevReplayTests`): keep both folders.

## Layout and workflow

- `perception/` is the runtime verifier (two persistent model workers: SAM3 in the `core` env,
  JEV in the qwen venv); `python -m perception` verifies one frame. `python -m perception.server`
  serves one `Verifier` over HTTP (port 8772 for the ObjectNav runs). The wire protocol and
  `/health` settings (`selector: jev_sam3`, `multiview`) are what `nav/gate` checks: keep them stable.
- `nav/` is the planner-agnostic navigation side (no ROS, no planner imports): `nav/gate`
  (client, evidence, `VerificationGate`, closed-loop `LiveApproach`), `nav/approach`
  (MPPI approach planner, decision flow), `nav/lastmile` (split navigator, medial
  planner, episode collision map), `nav/eval` (run-format scoring: `closer_attrib`,
  `nav_table`). `nav/README.md` is the API a planner adapter calls. Tests live next to
  the code: `python -m unittest discover -s nav -t .` (core env, `PYTHONPATH=/workspace`;
  `test_mppi_v15` takes ~1 min).
- `planners/ApexNav` (git submodule, branch `main`) holds only ApexNav-specific glue:
  `habitat_evaluation.py` hooks, ROS messages, run scripts (`scripts/run_pool.sh`,
  `run_worker.sh`, `stop_run.sh`, `zson.env` for the Verifier host and port), docker.
  Its compose file mounts this repo at `/workspace/ZSONverification` (on `PYTHONPATH`).
  Run outputs go to `planners/ApexNav/videos/<run>` (not tracked).
  `planners/VLFM` (fork MarfredBarrera/vlfm, remote `upstream` = rai-opensource/vlfm; no hooks yet) goes the same way.
  `planners/StopWatch` (amazon-far/stopwatch, branch `zson`; learned Qwen3-VL perception + policy) runs in its own
  container (`docker/compose.yaml`, `SW_GPU`). The zson branch replaces FlashAttention 4 (Hopper/Blackwell only) with SDPA
  for the L40S, and `stopwatch/eval/zson.py` puts the gate on its grounding text (opt-in via `$ZSON_VERIFIER_URL`). Runs:
  `scripts/run_pool.sh zson=<run> raw=<run>` (the ApexNav ovon_split200 episodes in StopWatch's clean set, 155), outputs
  in `planners/StopWatch/outputs/<run>`; eval data and HF cache in `/ICONAS/users/marfred/stopwatch_data`.
- `nav/eval/fp_*`: false-stop severity; outputs in `outputs/fp_severity/` (`items.tsv` and
  `boxes.tsv` are the frozen inputs). Pipeline order in the `nav/eval/fp_severity.py` docstring.
- Two conda envs in the container: `core` (SAM3, the verifier) and `sam3d` (the FP-severity
  analysis: SigLIP, OpenCV, sklearn). Run with `sam3d-env <env> python -m ...` inside the `dev`
  container; the repo is mounted at `/workspace`.
- `outputs/` and `data/` stay on the server; archive large finished runs to
  `/ICONAS/users/marfred/3DAwareVerification/` as one tar and delete the local copy (home quota 200 GB).
- Shared GPU server: check `nvidia-smi` and use an idle GPU before every GPU run.
- Before renaming, deleting or changing the signature of shared code, re-index
  with codebase-memory and check callers (`trace_path`); use grep otherwise.
- Tests: `sam3d-env core python -m unittest perception.test_perception` and
  `PYTHONPATH=/workspace sam3d-env core python -m unittest discover -s nav -t .`.
