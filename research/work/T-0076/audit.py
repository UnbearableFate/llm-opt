"""Read-only S0 audit of the sealed E-0016 rev 3 archives."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = Path("/home/yu/workspace/llm-opt")
R1 = "p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834"
FORKS = {"50M": ("ATT-0396-1", 2731), "100M": ("ATT-0398-1", 5783), "150M": ("ATT-0399-1", 8834)}
ARMS = ("full", "proj8", "proj16", "comp8", "fresh8", "fresh16")
FINGERPRINT = "59c327ffc4cf89970eb88f185a3593469d7af4c53103d20d3f1de41c18917c72"
DEV_FINGERPRINT = FINGERPRINT + ":dev:1024"
PRODUCTION_COMMIT = "0798202e7b949b587a224272c9af717e33e41e92"
RESAMPLES = 10_000
ATOL = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def verify_inputs(roots):
    """Verify the imported archive and the small external inputs used by this CLI."""
    extra = {("runs", f"{R1}/metrics.jsonl")}
    extra.update(("data", f"text/{split}.groups.json") for split in ("train", "probe", "dev"))
    extra.add(("data", "manifest.json"))
    verified = []
    with (HERE / "local-files.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (row["root"], row["relative_path"])
            if key[0] != "archive" and key not in extra:
                continue
            path = roots[key[0]] / key[1]
            require(path.stat().st_size == int(row["bytes"]), f"{path}: size differs from inventory")
            algorithm, expected = row["content_digest"].split(":")
            with path.open("rb") as source:
                if algorithm == "blake2b":
                    measured = hashlib.file_digest(source, lambda: hashlib.blake2b(digest_size=32))
                else:
                    measured = hashlib.file_digest(source, algorithm)
            require(measured.hexdigest() == expected, f"{path}: content differs from inventory")
            verified.append(path)
    return len(verified)


def validate_eval(data, baseline, *, path, step, fork_step):
    require(
        data["step"].item() == step and data["fork_step"].item() == fork_step
        and data["fingerprint"].item() == DEV_FINGERPRINT,
        f"{path}: evaluation step, fork or split fingerprint differs",
    )
    nll, tokens, ids = (data[k] for k in ("nll_sum", "n_tokens", "sample_ids"))
    require(
        nll.shape == tokens.shape == ids.shape == (980,)
        and nll.dtype == np.float64 and ids.dtype == tokens.dtype == np.int64
        and np.isfinite(nll).all() and (nll >= 0).all() and (tokens == 1024).all(),
        f"{path}: invalid NLL sums, sequence IDs or token counts",
    )
    # text(0).dev(1), length 1024, underlying writer's ordered evaluation indices 0..979.
    expected_ids = (1 << 56 | 1024 << 32) + np.arange(980, dtype=np.int64)
    require(np.array_equal(ids, expected_ids), f"{path}: dev IDs differ in value or order")
    require(np.isfinite(data["runner_style_sum"].item()), f"{path}: invalid Runner-style total")
    if baseline is not None:
        for key in ("sample_ids", "n_tokens"):
            require(np.array_equal(data[key], baseline[key]), f"{path}: unpaired {key}")


def load_evaluations(root, fork_step):
    result = {}
    count = 0
    for arm in ARMS:
        branch = root / arm
        steps = (0, 32, 64, 128) if arm == "full" else (32, 64, 128)
        for step in steps:
            path = branch / f"step-{step:04d}.npz"
            data = read_npz(path)
            validate_eval(data, result.get(("full", 0)), path=path, step=step, fork_step=fork_step)
            result[arm, step] = data
            count += 1
    path = root / "full/step-0000-repeat.npz"
    baseline = result["full", 0]
    repeat = read_npz(path)
    validate_eval(repeat, baseline, path=path, step=0, fork_step=fork_step)
    for key in ("nll_sum", "runner_style_sum"):
        require(np.array_equal(repeat[key], baseline[key]), f"{path}: fork repeat diverges for {key}")
    fork_check = read_json(root / "full/fork_check.json")
    require(
        fork_check["runner_evaluate_tokens"] == int(baseline["n_tokens"].sum())
        and fork_check["runner_evaluate_loss_sum"] == baseline["runner_style_sum"].item(),
        f"{path}: fork totals differ from archived Runner.evaluate",
    )
    return result, count + 1


def retention(nll, tokens, counts):
    """Compute token-weighted paired improvements and ratios directly from per-sequence sums."""
    nll = np.asarray(nll)
    token_total = tokens.sum()
    boot_tokens = counts @ tokens
    values = nll.sum(axis=1) / token_total
    deltas = nll[0] - nll[1:]
    improvements = deltas.sum(axis=1) / token_total
    boot_improvements = (counts @ deltas.T) / boot_tokens[:, None]
    full = improvements[0]
    full_boot = boot_improvements[:, 0]
    defined = full_boot > 0
    undefined = int((~defined).sum())
    full_interval = np.quantile(full_boot, [0.025, 0.975]).tolist()
    retentions = []
    for col, improvement in enumerate(improvements):
        point = float(improvement / full) if full > 0 else None
        interval = [None, None]
        if defined.any():
            ratio = boot_improvements[defined, col] / full_boot[defined]
            interval = np.quantile(ratio, [0.025, 0.975]).tolist()
        retentions.append({"retention": point, "interval": interval, "undefined": undefined})
    return {
        "v0": float(values[0]),
        "denominator": float(full),
        "denominator_interval": full_interval,
        "identifiable": full_interval[0] > 0,
        "arms": {arm: {"nll": float(value), **row}
                 for arm, value, row in zip(ARMS, values[1:], retentions, strict=True)},
    }


def compare_estimates(fork, measured, recorded, evaluations):
    differences = {}

    def diff(label, value, target):
        if value is None or target is None:
            require(value is target, f"{fork} {label}: undefined status changed")
            return
        delta = float(value - target)
        require(abs(delta) <= ATOL, f"{fork} {label}: {value} differs from {target}")
        differences[label] = delta

    base = recorded["primary"]
    require(recorded["sequences"] == 980 and recorded["tokens"] == 1_003_520,
            f"{fork}: recorded evaluation coverage differs")
    require(base["horizon"] == recorded["judged_horizon"] == 128 and recorded["extension"] is None,
            f"{fork}: recorded judged horizon differs")
    require(measured["identifiable"] == base["identifiable"]
            and recorded["status"] == ("identifiable" if measured["identifiable"] else "needs_extension"),
            f"{fork}: inferred identification differs from archive")
    diff("v0", measured["v0"], recorded["v0"])
    diff("full.denominator", measured["denominator"], base["delta_base"])
    for label, value, target in zip(("lo", "hi"), measured["denominator_interval"],
                                     base["delta_base_interval"], strict=True):
        diff(f"full.denominator.{label}", value, target)
    diff("full.v_full", measured["arms"]["full"]["nll"], base["v_full"])
    for (arm, step), row in evaluations.items():
        diff(f"{arm}.v{step}", row["nll_sum"].sum() / row["n_tokens"].sum(),
             recorded["v_curves"][arm][str(step)])
    for arm in ARMS[1:]:
        row, prior = measured["arms"][arm], recorded["retention_by_step"][arm]["128"]
        require(row["undefined"] == prior["resamples_undefined"], f"{fork} {arm}: undefined count differs")
        diff(f"{arm}.retention", row["retention"], prior["retention"])
        for label, value, target in zip(("lo", "hi"), row["interval"], prior["interval"], strict=True):
            diff(f"{arm}.retention.{label}", value, target)
    return differences


def compare_window(root, early, r1_steps):
    path = root / "replay/window_series.npz"
    window = read_npz(path)
    replay = read_json(root / "replay/replay.json")
    rows = read_rows(root / "replay/run/metrics.jsonl")
    require(len(rows) == 321 and replay["layout"]["size"] == 41_689_600, f"{path}: replay coverage")
    require(replay["start_step"] == early and replay["basis_steps"] == 64
            and replay["window_steps"] == 256 and replay["replayed_steps"] == 321,
            f"{path}: replay metadata differs")
    require([r["step"] for r in rows] == list(range(early + 1, early + 322)), f"{path}: replay step alignment")
    require([r["phase"] for r in rows] == ["basis"] * 64 + ["window"] * 256 + ["last"],
            f"{path}: replay phase boundary differs")
    require(window["step"].dtype == np.int64
            and np.array_equal(window["step"], np.arange(early + 65, early + 321)),
            f"{path}: window step alignment")
    scalar = ("lr", "log_lr", "loss", "grad_norm", "clip_coef", "d_norm",
              "log_rms_grad_pre_clip", "log_rms_grad_post_clip", "log_rms_exp_avg",
              "log_rms_exp_avg_sq", "log_rms_sqrt_exp_avg_sq")
    shapes = {key: (256,) for key in scalar}
    for rank in (8, 16):
        shapes.update({f"captured_r{rank}": (256,), f"x_r{rank}": (256, rank),
                       f"u_r{rank}": (256, rank), f"a_ref_r{rank}": (rank,)})
    require(set(window) == set(shapes) | {"step"}, f"{path}: window columns differ")
    for key, shape in shapes.items():
        value = window[key]
        require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
                f"{path}: invalid {key}")
    for key in ("lr", "loss", "grad_norm", "clip_coef", "d_norm"):
        np.testing.assert_array_equal(window[key], [row[key] for row in rows[64:-1]], err_msg=key)
    np.testing.assert_allclose(window["log_lr"], np.log(window["lr"]), atol=ATOL, rtol=0)
    grad_rms = window["grad_norm"] / np.sqrt(replay["layout"]["size"])
    np.testing.assert_allclose(window["log_rms_grad_pre_clip"], np.log(grad_rms), atol=ATOL, rtol=0)
    np.testing.assert_allclose(window["log_rms_grad_post_clip"], np.log(grad_rms * window["clip_coef"]),
                               atol=ATOL, rtol=0)
    for rank in (8, 16):
        np.testing.assert_allclose(window[f"x_r{rank}"][0], 0, atol=ATOL, rtol=0)
        capture = np.linalg.norm(window[f"u_r{rank}"], axis=1) * window["lr"] / window["d_norm"]
        np.testing.assert_allclose(capture, window[f"captured_r{rank}"], atol=ATOL, rtol=0)
    drift = replay["platform_drift"]
    loss_rel, lr_rel = log_drift(rows, r1_steps)
    require(np.isclose(loss_rel, drift["step_drift"]["max_relative"]["loss"], atol=ATOL, rtol=0)
            and lr_rel <= 1e-12, f"{path}: replay loss drift or LR check differs")
    state = {key: row["rel_l2"] for key, row in drift["fork_state"].items()}
    angles = {rank: row["max_angle_deg"] for rank, row in drift["fixed_basis_angles"].items()}
    revised = state["parameters"] <= 0.01 and loss_rel <= 0.01 and all(v <= 10 for v in angles.values())
    original = revised and all(v <= 0.01 for v in state.values())
    limits = drift["limits_check"]
    require(original == limits["original_state_rule"]["ok"] and revised == limits["ok"],
            f"{path}: original or revised drift rule differs")
    return {
        "first": int(window["step"][0]), "last": int(window["step"][-1]), "rows": 256,
        "zero_displacement_rows": int(np.count_nonzero(window["d_norm"] == 0)),
        "capture_mean": {str(r): float(window[f"captured_r{r}"].mean()) for r in (8, 16)},
        "replay_wall_seconds": replay["wall_seconds"], "replay_max_loss_rel": loss_rel,
        "original_rule_pass": original, "revised_rule_pass": revised,
        "state_rel_l2": state, "l4_max_angles_deg": angles,
    }


def log_drift(rows, r1_steps):
    return tuple(max(abs(row[key] - r1_steps[row["step"]][key]) / abs(r1_steps[row["step"]][key])
                     for row in rows) for key in ("loss", "lr"))


def verify_arms(root, fork_step, r1_steps):
    primary = root / "primary"
    grid = read_json(primary / "grid/summary.json")
    attempts = grid["attempts"]
    require(grid["ok"] and grid["parent_unchanged"] and [a["arm"] for a in attempts] == list(ARMS),
            f"{root}: primary grid incomplete")
    baseline = None
    for attempt in attempts:
        arm = attempt["arm"]
        path = primary / "grid" / attempt["run_id"] / "metrics.jsonl"
        steps = [r for r in read_rows(path) if r.get("metric") == "main_step"]
        require(len(steps) == 128 and all(r["accepted"] for r in steps), f"{path}: invalid arm length")
        sequence = [(row["sample_ids"], row["lr"], row["clock"], row["microbatches"]) for row in steps]
        require([r["clock"]["successful_steps"] for r in steps] == list(range(fork_step + 1, fork_step + 129))
                and attempt["commit"] == PRODUCTION_COMMIT and not attempt["dirty"] and attempt["seed"] == 0
                and attempt["initial_state"] == attempts[0]["initial_state"]
                and attempt["parent"] == attempts[0]["parent"]
                and attempt["parent"].endswith(f"/{R1}/checkpoints/step-{fork_step:06d}")
                and attempt["clock_delta"]["committed_main_tokens"] == 2_097_152
                and attempt["gradient_calls"] == sum(r["microbatches"] for r in steps) == 256,
                f"{path}: checkpoint, clock, code or backward counts differ")
        if arm == "full":
            baseline = sequence
            full_rows = [{**r, "step": r["clock"]["successful_steps"]} for r in steps]
            ids = [i for row in steps for i in row["sample_ids"]]
            require(len(ids) == len(set(ids)) == 2_048 and all(i >> 32 == 1024 for i in ids),
                    f"{path}: expected unique text.train length-1024 sample IDs")
        require(sequence == baseline, f"{path}: data, LR, decay or microbatch clock differs")
    loss_rel, lr_rel = log_drift(full_rows, r1_steps)
    recorded = read_json(primary / "run.json")["full_vs_r1_log"]["max_rel_difference"]
    require(loss_rel <= 0.01 and lr_rel <= 1e-12
            and np.isclose(loss_rel, recorded["loss"], atol=ATOL, rtol=0),
            f"{root}: full-arm comparison against R1 differs")
    return {"arms": len(attempts), "max_full_loss_rel": loss_rel, "gradient_calls_per_arm": 256}


def audit(roots):
    checked = verify_inputs(roots)
    archive = roots["archive"]
    prior = read_json(archive / "ATT-0401-1/summary.json")
    config = prior["config"]
    require((config["bootstrap_resamples"], config["bootstrap_seed"], config["alpha"],
             config["horizon"], config["retention_threshold"]) == (RESAMPLES, 0, 0.05, 128, 0.90),
            "historical bootstrap or gate configuration differs")
    rng = np.random.default_rng(0)
    counts = rng.multinomial(980, np.full(980, 1 / 980), size=RESAMPLES).astype(np.float64)
    r1_steps = {row["step"]: row for row in read_rows(roots["runs"] / R1 / "metrics.jsonl")}
    groups = {split: set(read_json(roots["data"] / "text" / f"{split}.groups.json"))
              for split in ("train", "probe", "dev")}
    require(read_json(roots["data"] / "manifest.json")["build_info"]["fingerprint"] == FINGERPRINT,
            "v2 data manifest fingerprint differs")
    for a, b in itertools.combinations(groups, 2):
        require(groups[a].isdisjoint(groups[b]), f"v2 text.{a} overlaps text.{b}")
    result = {}
    for fork, (attempt, early) in FORKS.items():
        root = archive / attempt / "outputs" / fork
        evaluations, n_files = load_evaluations(root / "primary/eval", early + 321)
        baseline = evaluations["full", 0]
        nll = [baseline["nll_sum"], *(evaluations[arm, 128]["nll_sum"] for arm in ARMS)]
        values = retention(nll, baseline["n_tokens"], counts)
        result[fork] = {
            **values,
            "differences_from_record": compare_estimates(fork, values, prior["checkpoints"][fork], evaluations),
            "evaluation_files": n_files,
            "window": compare_window(root, early, r1_steps),
            "primary_grid": verify_arms(root, early + 321, r1_steps),
        }
    identifiable = [fork for fork, values in result.items() if values["identifiable"]]
    holds = any(all(result[f]["arms"][arm]["retention"] >= 0.9 for f in identifiable)
                for arm in ("proj8", "proj16"))
    gate = "undetermined" if len(identifiable) < 2 else "pass" if holds else "fail"
    require(gate == prior["gate1"]["outcome"] and identifiable == prior["gate1"]["identifiable_checkpoints"],
            "recomputed historical gate differs")
    return {"verified_files": checked, "sequences_per_eval": 980, "tokens_per_eval": 1_003_520,
            "bootstrap_resamples": RESAMPLES, "gate": gate, "forks": result,
            "v2_text_group_counts": {key: len(value) for key, value in groups.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=PROJECT / "research/artifacts")
    parser.add_argument("--runs-root", type=Path, default=PROJECT.with_name("llm-opt-runs"))
    parser.add_argument("--data-root", type=Path, default=PROJECT.with_name("llm-opt-data") / "v2")
    parser.add_argument("--archive-only", action="store_true", help="Skip the synthetic fixtures")
    args = parser.parse_args()
    report = audit({"archive": args.archive_root, "runs": args.runs_root, "data": args.data_root})
    if not args.archive_only:
        from fixtures import run_fixtures

        report["fixtures"] = run_fixtures()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
