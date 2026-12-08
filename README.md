# ActID: active object identification for zero-shot ObjectNav

ActID cuts the false positives (false stops) of off-the-shelf zero-shot ObjectNav planners. When the planner commits
to a candidate object, JEV-27B-VL names the outlined object; a frozen gate on its naming distribution (entropy and
look-alike contention) decides whether the view is clear enough. A clear view is decided by SAM3. An unclear one
triggers a view-aware MPPI approach that collects views into a Dirichlet belief until it is confident, after which
the fused SAM3 verdict accepts or rejects the object. A rejection sends the planner back to exploring.

Results on 1000 HM3D-v2 val episodes (success / false positives, % of episodes):

| Planner | Baseline | + ActID |
|---|---|---|
| ApexNav (ROS1) | 75.6 / 12.4 | 78.8 / 6.1 |
| VLFM | 63.9 / 12.2 | 68.5 / 6.1 |

## Layout

- `perception/`: the verifier (`perception.Verifier`): two persistent model workers, SAM3 and JEV, plus the
  frozen JEV gate `perception/jev_gate_hm3d.json`. `python -m perception.server` serves it over HTTP.
- `nav/`: the planner-agnostic side, with no ROS and no planner imports.
  - `nav/gate`: HTTP client, the `VerificationGate` that answers a planner's verification request, and the
    closed-loop approach (`LiveApproach`).
  - `nav/approach`: the MPPI approach planner and the belief / decision rule.
  - `nav/lastmile`: the last-mile navigator that drives to an accepted object.
  - `nav/eval/apexnav_style.py`: the outcome bins and the numbers above.
- `planners/ApexNav_ros1_zson`: ROS1 ApexNav (upstream SYSU-STAR/ApexNav 049971b) with the gate hooks in
  `habitat_evaluation.py`, `habitat2ros/eval_node.py` and the C++ planner (`src/`). `run_ros1.sh` runs it.
- `planners/VLFM`: VLFM (upstream bdaiinstitute/vlfm 584ed56) with the gate hooks in `vlfm/policy/zson_adapter.py`.
  `scripts/run_pool.sh` runs it.
- `figures/`: scripts for the paper figures.
- `docker/`: the verifier image (`Dockerfile`, `compose.yaml` at the root) and the ApexNav image (`docker/apexnav`).

## Setup

Verifier container (SAM3 in the `core` env):

```bash
docker compose build && docker compose up -d dev
export HF_TOKEN=...                  # access to facebook/sam3
./scripts/download_models.sh         # SAM3 checkpoint to data/checkpoints/sam3
```

JEV runs in its own Python 3.12 venv inside the same container, at `/data/envs/qwen`:

```bash
docker compose exec dev bash -c "python3 -m venv /data/envs/qwen && /data/envs/qwen/bin/pip install -r docker/requirements-jev.txt"
# put the JEV-27B-VL release at /models/JEV-27B-VL, then quantize it once to /data/models/JEV-27B-VL-int8:
docker compose exec dev /data/envs/qwen/bin/python -m perception.jev quantize
```

Data: HM3D-v2 scenes and ObjectNav-v2 episodes in ApexNav's layout (`data/scene_datasets`, `data/datasets`), plus
the GroundingDINO, MobileSAM and YOLOv7 weights that ApexNav and VLFM use. Both planner containers read them from
`$APEXNAV_DATA`.

ApexNav container: build `docker/apexnav`, then create the ROS1 envs from the lockfiles in `docker/apexnav/envs`
and build the planner:

```bash
cd docker/apexnav && APEXNAV_DATA=/path/to/data docker compose up -d --build && cd ../..
docker exec apexnav bash /workspace/ZSONverification/docker/apexnav/ros1_envs.sh
docker exec apexnav bash /workspace/ZSONverification/planners/ApexNav_ros1_zson/ros1_glue/build.sh
docker exec apexnav bash /workspace/ZSONverification/planners/ApexNav_ros1_zson/ros1_glue/make_pyros.sh
```

VLFM container:

```bash
cd planners/VLFM/docker && VLFM_GPU=0 APEXNAV_DATA=/path/to/data VLFM_CACHE=/path/to/cache docker compose up -d --build
```

Every run uses one GPU for the planner's detectors and the verifier together; pick an idle one.

## Reproducing the paper runs

The verifier for the ApexNav runs (VLFM's `run_pool.sh` starts its own on port 8773):

```bash
docker compose exec -d dev bash -lc "sam3d-env core python -m perception.server --host 0.0.0.0 --port 8772 --gpu 0 \
    --log-dir outputs/server_8772 >> outputs/server_8772.out 2>&1"
docker compose exec dev sam3d-env core python -m perception.server ping http://localhost:8772
```

ApexNav, 1000 episodes with 3 workers on GPU 0. `GATE=0` is the baseline: upstream behaviour, with episode
records. Run it from `planners/ApexNav_ros1_zson` inside the container:

```bash
docker exec apexnav bash -c "GATE=1 bash run_ros1.sh 0 val1000_shuffled.txt 3 videos/hm3d_ros1_zson1000"
docker exec apexnav bash -c "GATE=0 bash run_ros1.sh 0 val1000_shuffled.txt 3 videos/hm3d_ros1_1000"
```

`VERIFIER_URL` defaults to `http://zsonverification-dev-1:8772`, the verifier container on the shared Compose
network; set it if your container name differs.

VLFM, both arms in sequence. Run it from `planners/VLFM` on the host:

```bash
GPU=0 ./scripts/run_pool.sh episodes_apexnav1000.tsv vlfm_zson=hm3d_rec_zson1000 vlfm_raw=hm3d_rec_raw1000
```

Outcome bins (success, false positive, stuck, ...), SPL and McNemar tests, read from the runs' own records on CPU:

```bash
python3 -m nav.eval.apexnav_style --out outputs/apexnav_style_auto
```

The run folders are listed in `ARMS` at the top of `nav/eval/apexnav_style.py`. The paper's ApexNav baseline was
upstream ApexNav 049971b, cloned to `planners/ApexNav_ros1`. Figures: `sam3d-env core python -m figures.fig_failures`
and the other `figures/fig_*.py` scripts.

## Tests

```bash
docker compose exec dev bash -lc "PYTHONPATH=/workspace sam3d-env core python -m unittest discover -s nav -t ."
docker compose exec dev sam3d-env core python -m unittest perception.test_perception
docker exec vlfm python -m unittest vlfm.policy.test_zson_adapter
```

## Licenses

ApexNav (`planners/ApexNav_ros1_zson`, GPL-3.0, including LKH, see `src/planner/utils/lkh_mtsp_solver/LKH/README.txt`)
and VLFM (`planners/VLFM`, MIT) keep their upstream licenses in their folders.
