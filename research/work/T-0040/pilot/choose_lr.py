"""Pre-registered pilot rule (design-draft.md, pilot rule 1): lowest fast-arm V_end at T among peak LRs
1e-4, 3e-4, 6e-4; if the best is within 0.005 of 3e-4's, keep 3e-4. Prints the chosen label."""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
final = {}
for lr in ("1e-4", "3e-4", "6e-4"):
    rows = [json.loads(line) for line in (out / f"fast_{lr}" / "eval.jsonl").read_text().splitlines() if line]
    last = max(rows, key=lambda r: r["step"])
    if last["step"] != 3051:
        sys.exit(f"fast_{lr} did not finish: last eval at {last['step']}")
    final[lr] = last["V_end"]
best = min(final, key=final.get)
choice = "3e-4" if final["3e-4"] - final[best] <= 0.005 else best
(out / "lr_choice.json").write_text(json.dumps({"V_end_T": final, "best": best, "chosen": choice}, indent=1))
print(choice)
