# ZSONverification: ActID, active object identification for zero-shot ObjectNav

Code for ActID (RSS 2027 extended abstract): it halves the false positive rate of ApexNav and VLFM on 1000 HM3Dv2 episodes.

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
`planners/` the planners wired to it (ROS1 ApexNav in `planners/ApexNav_ros1_zson`, VLFM in `planners/VLFM`).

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
(figures: OpenCV, matplotlib); JEV runs in the qwen venv `/data/envs/qwen`.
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
ApexNav runs: `docker exec apexnav bash /workspace/ZSONverification/planners/ApexNav_ros1_zson/run_ros1.sh GPU EPISODES W OUT`
with `GATE=1` (see its header; the Verifier at `VERIFIER_URL`). Check `nvidia-smi` and pick an idle GPU first.

## Paper numbers and figures

```bash
python3 -m nav.eval.apexnav_style          # outputs/apexnav_online/apexnav_style_auto/summary.tsv (Table I, Figs. 3, 6)
python3 -m nav.eval.apexnav_style --eye    # eye-verified breakdown (labels/ledger.tsv)
sam3d-env sam3d python -m nav.figures.fig_failures; sam3d-env sam3d python -m nav.figures.fig_failure_shift
```

## Code

- `perception/`: `Verifier`, model workers, decision rules, JEV gate, HTTP server.
  Tests: `sam3d-env core python -m unittest perception.test_perception`.
- `nav/`: gate, approach, last mile, evaluation (`nav/eval`: outcome bins, eye SPL; `nav/figures`: paper figures). Tests: `PYTHONPATH=/workspace sam3d-env core python -m unittest discover -s nav -t .`.
- `planners/`: ROS1 ApexNav and VLFM with the ActID hooks (vendored from their forks). `docker/apexnav`: the apexnav container.

Earlier studies (ROS2 ApexNav port, FP severity, StopWatch, SAM3D view selection) are in git history only.
