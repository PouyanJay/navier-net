"""The default run is the paper's run.

The paper (``paper/flow-reversal``) reports the run ``ghost15-15-s0``; its
configs as saved are under ``results/``. The launcher's recipe
(``scripts/modal_bench.py``), composed the way the launcher composes each of
its two launches, must give those configs key for key, so the run the repo
makes by default is the run the paper reports.
"""

from __future__ import annotations

import ast
import contextlib
import math
from pathlib import Path

from omegaconf import OmegaConf

from .conftest import make_config

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts" / "modal_bench.py"
RESULTS = REPO / "results"


def _launcher_constants() -> dict:
    """The launcher's module-level constants, read without importing Modal."""
    tree = ast.parse(LAUNCHER.read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                with contextlib.suppress(ValueError):
                    values[target.id] = ast.literal_eval(node.value)
    return values


def _main_defaults() -> dict:
    """The defaults of the launcher's entry point (a constant's name read as
    its value)."""
    tree = ast.parse(LAUNCHER.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    names = [a.arg for a in main.args.args]
    constants = _launcher_constants()
    values = [
        constants[d.id] if isinstance(d, ast.Name) else ast.literal_eval(d)
        for d in main.args.defaults
    ]
    return dict(zip(names[len(names) - len(values) :], values, strict=True))


def _composed(stage_extra: list[str], run_name: str = "ghost15-15-s0") -> dict:
    """The config of one launch's evaluate stage, as the launcher composes it
    (``_cli``, ``_common`` and the launch's own overrides)."""
    k = _launcher_constants()
    overrides = [
        "paths.root=/root/navier-net",
        f"dataset={k['DATASET']}",
        *k["RECIPE"],
        f"run_name={run_name}",
        "training.seed=0",
        "training.device=cuda",
        f"training.checkpoint_every={k['CHECKPOINT_EVERY']}",
        *stage_extra,
        "stage=evaluate",
    ]
    return OmegaConf.to_container(make_config(overrides), resolve=True)


def _saved(run: str) -> dict:
    return OmegaConf.to_container(
        OmegaConf.load(RESULTS / run / ".hydra" / "config.yaml"), resolve=True
    )


def _differences(mine, saved, prefix: str = "") -> list[str]:
    if isinstance(mine, dict) and isinstance(saved, dict):
        out = []
        for key in sorted(set(mine) | set(saved)):
            if key not in mine or key not in saved:
                out.append(
                    f"{prefix}{key}: only in {'the saved run' if key in saved else 'ours'}"
                )
            else:
                out += _differences(mine[key], saved[key], f"{prefix}{key}.")
        return out
    return [] if mine == saved else [f"{prefix[:-1]}: {mine!r} against {saved!r}"]


def test_the_launcher_makes_the_papers_run_by_default():
    k = _launcher_constants()
    assert k["DATASET"] == "Series-1-w300"
    assert k["RECIPE"] == [
        "experiment=ghost_w300",
        "model=paper",
        "training=paper",
        "scales=paper",
    ]
    assert k["GPU"] == "H100"
    assert k["DRAIN_FROM_STEP"] == 5000
    defaults = _main_defaults()
    assert defaults["mode"] == "paper"
    assert defaults["seeds"] == "0"
    assert defaults["gpu"] == "H100"


def test_the_second_launch_is_the_papers_run_key_for_key():
    """Steps 5,001 to 12,000, the drained part on: the run the paper reports."""
    assert _differences(_composed(["model.depth_drain=true"]), _saved("ghost15-15-s0")) == []


def test_the_first_launch_is_the_papers_first_part_key_for_key():
    """Steps 1 to 5,000, no drained part (the step-5,000 save the root law is
    fitted to). The paper's first part left the drained part's three settings
    at their defaults; they do nothing while it is off."""
    k = _launcher_constants()
    mine = _composed([f"training.steps={k['DRAIN_FROM_STEP']}"])
    assert mine["model"]["depth_drain"] is False
    inert = {
        f"model.{key}: {mine['model'][key]!r} against {default!r}"
        for key, default in (
            ("depth_drain_tolerance_um", 10.0),
            ("depth_drain_price_Pa", 5.0),
            ("depth_drain_ease", 0.0),
        )
    }
    assert set(_differences(mine, _saved("ghost15-15-s0-step5000"))) == inert


def test_the_recipe_holds_the_papers_table_of_settings():
    """Appendix A's table, item by item, where the config states it directly."""
    cfg = _composed(["model.depth_drain=true"])
    model, training, experiment, scales = (
        cfg["model"],
        cfg["training"],
        cfg["experiment"],
        cfg["scales"],
    )
    assert (scales["L_ref_um"], scales["U_ref"], scales["dT_ref_K"]) == (300.0, 0.2, 1.0)
    assert experiment["flow_rate_mL_hr"] == 15.0
    assert (model["unsteady_inflow_min"], model["unsteady_inflow_max"]) == (0.93333, 1.06667)
    assert (experiment["heater_edge_um"], experiment["hot_zone_end_um"]) == (233.0, 600.0)
    assert (experiment["q_hot_W_cm2"], experiment["q_wall_W_cm2"]) == (6.5, 0.75)
    assert experiment["microlayer_um"] == 3.5
    assert (model["laplace_condition"], model["laplace_root"], model["laplace_weighting"]) == (
        "pointwise",
        "exclude",
        "length",
    )
    assert (model["hidden"], model["layers"]) == (112, 6)
    for field in ("p", "T"):
        assert (model["per_field"][field]["hidden"], model["per_field"][field]["layers"]) == (
            149,
            8,
        )
    assert model["per_field"]["T"]["fourier_scales"] == [3.0, 10.0]
    assert model["fourier_feats"] == 80 and model["fourier_scale"] == 3.0
    assert model["depth_drain"] is True
    assert model["depth_drain_tolerance_um"] == 5.0
    assert model["depth_drain_price_Pa"] == 20.0
    assert model["depth_drain_ease"] == 1.0
    assert training["causal_time_chunks"] == 32
    assert training["instant_grid"] + 1 == 2049
    assert (training["n_coll"], training["n_bc"]) == (19456, 3264)
    assert training["weights"]["laplace"] == 10.0
    assert training["grad_clip"] == 50.0
    assert training["steps"] == 12000 and training["stage_b_warmup_steps"] == 3000
    assert training["seed"] == 0


def test_the_pressure_jump_coefficients_are_the_papers():
    """The paper states beta_a = 3.72 and beta_r = 1.13, each the coefficient
    of Ca^(2/3) itself."""
    from naviernet.physics.residuals import BRETHERTON_COEFF, BRETHERTON_RECEDING_COEFF

    assert math.isclose(BRETHERTON_COEFF, 3.72, abs_tol=0.005)
    assert math.isclose(BRETHERTON_RECEDING_COEFF, 1.13)
