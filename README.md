# ZSONverification: verifying target detections in zero-shot ObjectNav

A zero-shot ObjectNav planner stops when it believes it sees the target; many of
its failures are false stops at look-alikes. This repository adds a verification
gate that a planner calls before it may stop:

1. **JEV-27B-VL** names the object outlined by the planner's mask; a frozen gate on its
   naming distribution (entropy and look-alike contention) decides whether the view is
   clear enough. If not, the answer is `insufficient` and the planner approaches for a clearer view.
2. **SAM3** decides: its top category over a closed vocabulary on the frame, or the
   fused (evidential) belief over the close-range views of the object.

`perception/` is the verifier (selector `jev_sam3`), `nav/` the planner-agnostic gate,
approach and last-mile navigation (`nav/README.md` is the API a planner calls), and
`planners/` the planners wired to it (ApexNav, VLFM, StopWatch; git submodules).

## Setup

```bash
cp .env.example .env
docker compose build
export HF_TOKEN=...                         # approved SAM3 model access
./scripts/download_models.sh
./scripts/check_dependencies.sh
```

For rootless Docker, add `-f compose.yaml -f compose.rootless.yaml` to Compose
commands. The image has two conda envs: `core` (SAM3, the verifier) and `sam3d`
(the FP-severity analysis: SigLIP, OpenCV); JEV runs in the qwen venv `/data/envs/qwen`.
`sam3d-env <env> python ...` runs in one. JEV's weights: NAS `/ICONAS/users/marfred/models`,
quantized once to `/data/models/JEV-27B-VL-int8` (`python -m perception.jev quantize`).

## Verifier

```python
from perception import Verifier

with Verifier(vocabulary=["chair", "couch", "bed", "toilet", "tv", "table", "cabinet"], gpu=0) as verifier:
    verdict = verifier.verify(rgb, mask, target="chair")     # status: correct / wrong / insufficient
    views = verifier.verify_views(images, masks, "chair", keys=[(step, index), ...], forced=True)
```

- `rgb`/`mask`: paths, PIL images or arrays (mask nonzero on the object). Without a mask,
  `verifier.segment(rgb, "chair")` returns SAM3 instances `[(mask, score, box)]`.
- The models load once in two worker processes (SAM3, JEV) and stay loaded. The `Verifier`
  runs inside the container, or on the host via `docker exec` into `$PERCEPTION_CONTAINER`.

One frame from the command line: `sam3d-env core python -m perception --image frame.png --target chair --gpu 0`.

### HTTP service (the planners' containers)

```bash
sam3d-env core python -m perception.server --host 0.0.0.0 --port 8772 --gpu 0 --log-dir outputs/apexnav_online/<run>/server
sam3d-env core python -m perception.server ping http://localhost:8772
```

`GET /health`, `POST /verify`, `/verify_views`, `/name` (JEV naming for the approach belief)
and `/detect` (SAM3 as the approach detector); see the `perception/server.py` docstring.
Planner run scripts start it themselves (`planners/ApexNav/scripts/run_pool.sh`, host and
port in `zson.env`). Check `nvidia-smi` and pick an idle GPU first.

## False-stop severity

Are the false stops the verifier removes obvious, and the ones it lets through ambiguous?
Scored on the decision frame of every eye-labelled false stop (baseline vs +verifier, ApexNav
and VLFM, 1000 HM3D episodes) plus real-goal stops as reference; outputs in `outputs/fp_severity/`.

```bash
sam3d-env sam3d python -m nav.eval.fp_masks index          # stopped-object mask/box per item
CUDA_VISIBLE_DEVICES= sam3d-env sam3d python -m nav.eval.fp_siglip   # SigLIP relevancy of the object crop
sam3d-env sam3d python -m nav.eval.fp_llm_judge make       # blind images for the LLM judges
sam3d-env sam3d python -m nav.eval.fp_llm_judge analyze    # after the opus/sonnet ratings
sam3d-env sam3d python -m nav.eval.fp_plot lerf            # pooled figures
```

- **SigLIP relevancy** (`fp_siglip`): LERF-style relevancy of the goal on a crop around the stopped
  object (`lerf`), and the goal's relative rank among ScanNet200 labels (`rel_sem_sep`).
- **LLM judges** (`fp_llm_judge`, rubric `nav/eval/fp_llm_rubric.md`): Opus and Sonnet rate each
  outlined object 1 (goal is there) to 5 (obvious mistake), blind to arm and planner.

## Code

- `perception/`: `Verifier`, model workers, decision rules, JEV gate, HTTP server.
  Tests: `sam3d-env core python -m unittest perception.test_perception`.
- `nav/`: gate, approach, last mile, evaluation (`nav/eval`: CLOSER-style attribution, tables,
  eye SPL, FP severity). Tests: `PYTHONPATH=/workspace sam3d-env core python -m unittest discover -s nav -t .`.
- `planners/`: ApexNav, VLFM, StopWatch glue (submodules).

The SAM3D view-selection study, ViewActive and the Objaverse harness were removed on 2026-11-23
(git history before that date; data in NAS `3DAwareVerification/archives/zson_cleanup_2026-11-23.tar`).
