"""Constant-SGD-step screen for H-0060, before any quench experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from physopt.experiments.n9_k import Committee, GaussianMixture, Simulation

MANIFEST = Path(__file__).resolve().parents[1] / "configs/n9_k_screen/arms.yaml"
STARTS = ("near_symmetric", "specialized")


def _gain(response):
    """Excess matched cosine over row mean, fixing row identities across time."""
    rows, cols = linear_sum_assignment(response, maximize=True)
    return float(np.mean(response[rows, cols] - response.mean(axis=1)))


def window(observations, common_assignment):
    responses = np.stack([obs.responses for obs in observations])
    mean_response = responses.mean(axis=0)
    rows, columns = common_assignment
    assignments = np.stack([obs.specialization_assignment for obs in observations])
    # Count each pair of distinct probe times once, comparing the same unit row.
    first, second = np.triu_indices(len(observations), k=1)
    retention = np.mean(assignments[first] == assignments[second])
    return {
        "persistent": _gain(mean_response),
        "common_gain": float(np.mean(mean_response[rows, columns] - mean_response.mean(axis=1))),
        "identity_retention": float(retention),
        "instantaneous": float(np.mean([obs.specialization for obs in observations])),
        "rms_norm": float(np.sqrt(np.mean([obs.row_norms**2 for obs in observations]))),
        "mean_defects": float(np.mean([obs.defect for obs in observations])),
        "mean_error": float(np.mean([obs.generalization_error for obs in observations])),
    }


def label_windows(early, late, size):
    """Conservative candidate screen. Ambiguous or drifting windows remain unresolved."""
    for name in ("persistent", "instantaneous", "common_gain"):
        if abs(late[name] - early[name]) > 0.075:
            return "unresolved"
    if min(early["rms_norm"], late["rms_norm"]) <= 0:
        return "unresolved"
    if abs(np.log(late["rms_norm"] / early["rms_norm"])) > np.log(1.2):
        return "unresolved"
    if min(early["common_gain"], late["common_gain"]) >= 0.70:
        return "ordered"
    weak_alignment = max(early["instantaneous"], late["instantaneous"]) <= 0.55
    mixed_identities = max(early["identity_retention"], late["identity_retention"]) <= 2 / size
    if weak_alignment and mixed_identities:
        return "disordered"
    return "unresolved"


def agreement(labels):
    return labels[0] if labels and all(label == labels[0] for label in labels) else "unresolved"


def bracket(etas, labels):
    """Tightest ordered-to-disordered bracket, ignoring ambiguous interior cells."""
    ordered = [eta for eta, label in zip(etas, labels, strict=True) if label == "ordered"]
    disordered = [eta for eta, label in zip(etas, labels, strict=True) if label == "disordered"]
    if ordered and disordered and max(ordered) < min(disordered):
        return [max(ordered), min(disordered)]
    return None


def run_cell(sim, eta, steps, destination):
    stride, remainder = divmod(steps, 32)
    if stride == 0 or remainder:
        raise ValueError("steps must be a positive multiple of 32")
    observations = [sim.observe()]
    observations += sim.advance(steps, eta=eta, observe_every=stride)
    finite = [obs.finite for obs in observations]
    size = len(observations[0].row_norms)
    arrays = {"finite": finite, "step": [obs.step for obs in observations]}
    for name, shape in (("responses", (size, size)), ("pair_measure", (size, size)),
                        ("row_norms", (size,)), ("generalization_error", ()),
                        ("defect", ()), ("specialization", ())):
        arrays[name] = [getattr(obs, name) if obs.finite else np.full(shape, np.nan)
                        for obs in observations]
    np.savez_compressed(destination, **arrays)
    if not all(finite):
        return {"label": "unresolved", "reason": "nonfinite"}
    return classify_late_probes(observations[17:25], observations[25:33])


def classify_late_probes(early_probes, late_probes):
    mean_response = np.mean([obs.responses for obs in early_probes + late_probes], axis=0)
    common_assignment = linear_sum_assignment(mean_response, maximize=True)
    early = window(early_probes, common_assignment)
    late = window(late_probes, common_assignment)
    return {"label": label_windows(early, late, len(mean_response)), "early": early, "late": late}


def run_arm(name, seed, config, output):
    toy = (Committee(config["k"], config["n"], config["output_noise"]) if name == "committee"
           else GaussianMixture(config["k"], config["sigma"], config["separation"]))
    output.mkdir(parents=True, exist_ok=False)
    settings = []
    for index, eta in enumerate(config["etas"]):
        starts = {}
        for start in STARTS:
            sim = Simulation(toy, seed=seed, initialization=start, jitter=config["jitter"],
                             eval_size=config["eval_size"])
            starts[start] = run_cell(sim, eta, config["steps"], output / f"eta{index}-{start}.npz")
        label = agreement([cell["label"] for cell in starts.values()])
        settings.append({"eta": eta, "starts": starts, "label": label})
    labels = [row["label"] for row in settings]
    result = {"arm": name, "seed": seed, "config": config, "settings": settings,
              "metrics": {f"{label}_settings": labels.count(label)
                          for label in ("ordered", "disordered", "unresolved")}}
    (output / "screen.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def pooled(result_paths):
    arms = yaml.safe_load(MANIFEST.read_text())["arms"]
    runs = [json.loads(path.read_text()) for path in result_paths]
    expected = {(arm["name"], seed) for arm in arms for seed in arm["seeds"]}
    if len(runs) != len(expected) or {(run["arm"], run["seed"]) for run in runs} != expected:
        raise ValueError("need exactly the four sealed arm/seed outputs")
    summary = {}
    for arm in arms:
        configs = arm["config"]
        group = [run for run in runs if run["arm"] == arm["name"]]
        etas = configs["etas"]
        if any(run["config"] != configs or [s["eta"] for s in run["settings"]] != etas
               for run in group):
            raise ValueError("configuration or eta grid mismatch")
        labels = [agreement([run["settings"][i]["label"] for run in group])
                  for i in range(len(etas))]
        summary[arm["name"]] = {"etas": etas, "labels": labels, "bracket": bracket(etas, labels)}
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=["committee", "mixture"], required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--out", type=Path, required=True)
    combine = sub.add_parser("pool")
    combine.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "pool":
        print(json.dumps(pooled(args.results), indent=2))
        return
    spec = next(arm for arm in yaml.safe_load(MANIFEST.read_text())["arms"]
                if arm["name"] == args.arm)
    if args.seed not in spec["seeds"]:
        parser.error("seed outside sealed design")
    run_arm(args.arm, args.seed, spec["config"], args.out)


if __name__ == "__main__":
    main()
