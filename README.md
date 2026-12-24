<div align="center">

<img src="apps/web/public/brand/navnet-mark.svg" width="84" height="84" alt="NavierNet" />

# NavierNet

**Ten camera frames of a boiling bubble in, the velocity, pressure and temperature around it out.**

[![License: GPL v3](https://img.shields.io/badge/License-GPL_v3-2e6cca?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](.python-version)
[![PyTorch](https://img.shields.io/badge/PyTorch-PINN-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](src/naviernet)

</div>

A high-speed camera sees only a bubble's outline. NavierNet fits a physics-informed neural network to
those outlines and to the conservation laws at once, and so recovers the fields the camera cannot see,
at any instant between the frames. The case studied is FC-72 boiling in a 300 × 150 µm heated channel.

## How it works

Training runs in two stages.

1. **Outline.** The bubble is an explicit capsule rooted at the nucleation site. It is fitted to the
   traced outlines (the centre of the dark rim, made mirror-symmetric about the channel), then frozen.
2. **Fields.** With the outline fixed, the network solves for the flow, pressure and temperature
   around it.

The physics, in the depth-averaged 2D model:

| | |
|---|---|
| Flow | Brinkman law with the liquid's inertia: pressure against the floor and ceiling drag and in-plane viscous friction |
| Channel | Developed velocity profile at the inlet, its rate learned in time between 14 and 16 mL/h; a stress-free outlet 1 mm past the view, its pressure left free |
| Bubble edge | Moves with the liquid; held at the boiling point; Young–Laplace imposed point by point away from the root, which sets the vapour pressure |
| Heat | Liquid energy equation, two heater zones on the floor |
| Evaporation | A thin film under the bubble dries out as the floor heats it; the total vapour made is held to the bubble's measured growth |

## Where it stands

The default run is the one the paper reports (`paper/flow-reversal`): `ghost15-15-s0`, one seed. It
starts about 5 ms before the first image from a seed bubble, runs the channel 1 mm past the camera's
view, includes the liquid's inertia, learns the inflow in time between 14 and 16 mL/h, and holds
frame 6 out of every target. From step 5,000 it also reports the drained part: the smallest
correction to the forces on the bubble's edge that makes them agree with the measured shape. From
the paper:

| | |
|---|---|
| Backflow beside the head | The liquid in the gaps reverses during the event. It sets in when the inflow falls below a critical inflow, which rises from about 5 to 23.5 mL/h as the body thins; for 14 to 20 mL/h it begins 3.0 to 4.1 ms after the first image |
| Pressure jump at the edge | 2.1 to 3.3 Pa (rms) off Young–Laplace in the first eight frames, the root law taken out, for a jump of 100 to 190 Pa |
| Outline rebuilt from the pressure | Overlap 0.94 to 0.97 in the first seven frames with the drained part left in (it is at most 0.2 Pa there); 0.78 in the last frame, where it is 8.3 Pa |
| Momentum residual | 5 to 26% of the size of its terms |
| Forecast | The outline one frame ahead, from its history: about 2 µm (rms) |
| Still open | The momentum balance in the open liquid; zero shear beside the head; the force balance at the head in the last frame |

Every run's results are in `results/`, one folder per run, and the studies behind the drained part
and the forecast in `studies/`.

Every run ends with an audit and a report: the five-check gate, these relative errors, and figures of
every field.

## Quick start

```bash
make run    # install everything, start the API and the web app, print the URLs
make test   # Python and web tests
make lint   # ruff, eslint, tsc
```

The paper's run from the command line, in its two launches (the drained part starts at step
5,000, fitted to the pressure trained by then):

```bash
naviernet dataset=Series-1-w300 experiment=ghost_w300 model=paper training=paper scales=paper run_name=paper-s0 training.steps=5000
naviernet dataset=Series-1-w300 experiment=ghost_w300 model=paper training=paper scales=paper run_name=paper-s0 model.depth_drain=true training.steps=7000
naviernet --cfg job --resolve        # print the composed config, run nothing
```

The second command trains the 7,000 steps left to 12,000; the paper's run was made on an H100.
On a rented H100 through [Modal](https://modal.com), both launches in one container (about three
hours), with a report afterwards:

```bash
modal run scripts/modal_bench.py
python scripts/run_report.py paper-s0
```

`tests/test_paper_run.py` holds this recipe to the paper's run, setting for setting.

The outline fit is cached and reused by every later run on the same outlines, settings and code.

The raw camera frames are not in the repository. Put TIFFs in `data/raw/<name>/` with a matching
`configs/experiment/<name>.yaml`, or upload them in the browser.

## Layout

| | |
|---|---|
| `src/naviernet` | The solver: models, physics, training, audit |
| `configs` | [Hydra](https://hydra.cc) configs; `model/paper.yaml`, `training/paper.yaml` and `scales/paper.yaml` with `experiment/ghost_w300.yaml` are the paper's run |
| `apps/api`, `apps/web` | FastAPI server and React app over the same pipeline |
| `scripts` | Modal runs, run reports |
| `results` | Every run's configs, logs and scores (no checkpoints) |
| `studies` | The drain-loss study, the frame-11 forecast and the pinch-off reading |
| `paper/flow-reversal` | The paper on the run `ghost15-15-s0`: report, article, evidence, figures and slides |

The server has no authentication and can start training jobs. Keep it on a local or trusted network.

## License

[GNU GPL-3.0](LICENSE)
