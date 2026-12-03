"""Execute the registered cases serially and retain a summary of response validity."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

MANIFEST = Path(__file__).resolve().parents[3] / "src/physopt/configs/n9_extensions/arms.yaml"


def integral_audit(steps, components):
    ratios = {}
    for stage in steps:
        fit = next((item for item in stage["fits"] if item["components"] == components), None)
        exact = stage["exact_audit"]["stationary_tau_integral"]
        ratios[stage["name"]] = fit["tau_integral"] / exact if exact > 0 and fit else None
    if set(ratios) != {"small", "half", "quarter"} or len(steps) != 3:
        raise ValueError("incomplete staircase")
    return {"ratios": ratios, "resolved": all(
        value is not None and 0.9 <= value <= 1.1 for value in ratios.values()
    )}


def summarize_gaussian(result):
    audit = integral_audit(result["staircase"], result["primary_components"])
    eligible = audit["resolved"] and not result["response_reasons"] and not result["diagnostic_only"]
    comparisons = []
    for slope in result["slopes"]:
        for name, fit in slope["observables"].items():
            delta = fit["slope_minus_beta"]
            comparisons.append(dict(power=slope["power"], observable=name, difference=delta,
                                    positive=eligible and fit["status"] == "within_tolerance"))
    return {"integral_audit": audit, "eligible": eligible, "comparisons": comparisons}


def summarize(record):
    result = record["result"]
    if record["command"] == "river":
        return summarize_gaussian(result)
    if record["command"] == "sharpness":
        return {name: summarize_gaussian(value) for name, value in result.items()}
    if record["command"] == "adam":
        return {"scaling": result["scaling"], "slopes": result["slopes"]}
    rows = []
    for cell in result["cells"]:
        rows.append(dict(rho=cell["rho"], measured_rule=cell["source_50_percent"],
                         headroom=cell["headroom"], resolved=cell["headroom_resolved"],
                         integral_audit=integral_audit(cell["staircase"], 3),
                         area_control=cell["matched_reproduces_ns_gain"]))
    return rows


def run(output):
    arm, = yaml.safe_load(MANIFEST.read_text())["arms"]
    output.mkdir(exist_ok=False)
    summaries = {}
    for case in arm["config"]["cases"]:
        path = output / (case["name"] + ".json")
        subprocess.run([sys.executable, "-B", "-m", "physopt.experiments.n9_extensions",
                        case["command"], *case["args"], "--out", str(path)], check=True)
        summaries[case["name"]] = summarize(json.loads(path.read_text()))
    (output / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
