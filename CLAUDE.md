# CLAUDE.md (ZSONverification, formerly 3DAwareVerification)

## Project goal

**ActID** (RSS 2027 extended abstract, `~/papers/ZSON_latex/ActID_RSS2027.pdf`): uncertainty-aware active object
identification that cuts false positives (false stops) of off-the-shelf zero-shot ObjectNav planners. When the planner
commits to a candidate, JEV-27B-VL's naming distribution gives an uncertainty score (entropy + look-alike contention,
the frozen JEV gate); if uncertain, a view-aware MPPI approach collects views into a Dirichlet belief until it is
confident; SAM3 then accepts or rejects (`perception.Verifier`, selector `jev_sam3`). A rejection resumes exploration.
Paper runs (1000 HM3Dv2 val episodes, ApexNav-style automatic bins, `nav.eval.apexnav_style`):
- ApexNav (ROS1): `planners/ApexNav_ros1/videos/hm3d_ros1_1000` (S 75.6, FP 12.4) vs
  `planners/ApexNav_ros1_zson/videos/hm3d_ros1_zson1000` (S 78.8, FP 6.1).
- VLFM: `planners/VLFM/outputs/hm3d_rec_raw1000` (S 63.9, FP 12.2) vs `hm3d_rec_zson1000` (S 68.5, FP 6.1).
Eye-verified breakdown (appendix): `outputs/apexnav_online/labels/ledger.tsv`, `apexnav_style --eye`.

Everything in the repo should serve this paper. Remove outdated code and data rather than keeping parallel versions.
Earlier studies (ROS2 ApexNav port, hybrid stepping, FP severity, StopWatch, SAM3D view selection) are in git history
only; the 2026-12-07 cleanup deleted their runs. The unfinished MPPI open-decision cost is on branch `mppi-open-decision`.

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
  planner, episode collision map), `nav/eval` (outcome bins `apexnav_style`), `nav/figures` (paper figure scripts `fig_*`). `nav/README.md` is the API a planner adapter calls. Tests live next to
  the code: `python -m unittest discover -s nav -t .` (core env, `PYTHONPATH=/workspace`;
  `test_mppi_v15` takes ~1 min).
- All code is tracked in this repo (one branch; no submodules). `planners/ApexNav_ros1_zson` is ROS1 ApexNav
  (upstream SYSU-STAR/ApexNav 049971b; gate commit history in the local branch after_abstract_submission of planners/ApexNav_ros1) with the gate: `habitat_evaluation.py`, `ros1_glue/`,
  `run_ros1.sh` (`GATE=1`, `NAV_SPLIT`; `GATE=0` = baseline with records). Both run in the `apexnav` container
  (`docker/apexnav`; `planners/ApexNav_ros1` is an untracked upstream clone, the baseline run's code; its ROS1 conda envs live only in the running container, so never recreate it without
  `docker commit`). `data` links to `/workspace/ApexNav/data` = NAS `/ICONAS/users/marfred/apexnav_data`.
  Run outputs go to `videos/<run>` (not tracked).
- `planners/VLFM` (from fork MarfredBarrera/vlfm, upstream rai-opensource/vlfm; `vlfm/policy/zson_adapter.py`) runs in the `vlfm` image;
  outputs in `planners/VLFM/outputs/<run>`.
- Two conda envs in the dev container: `core` (SAM3, the verifier) and `sam3d` (figures: OpenCV, matplotlib, scipy). Run with `sam3d-env <env> python -m ...` inside the `dev`
  container; the repo is mounted at `/workspace`.
- `outputs/` and `data/` stay on the server; archive large finished runs to
  `/ICONAS/users/marfred/3DAwareVerification/` as one tar and delete the local copy (home quota 200 GB).
- Shared GPU server: check `nvidia-smi` and use an idle GPU before every GPU run.
- Before renaming, deleting or changing the signature of shared code, re-index
  with codebase-memory and check callers (`trace_path`); use grep otherwise.
- Tests: `sam3d-env core python -m unittest perception.test_perception` and
  `PYTHONPATH=/workspace sam3d-env core python -m unittest discover -s nav -t .`.
