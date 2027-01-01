"""Compute the B3-S selective metrics from the stored per-item results."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
results = json.loads((DATA / "api_results_final.json").read_text(encoding="utf-8"))
b3 = next(x for x in results if x["name"] == "B3_Full_Consistency")["items"]
answered = [x for x in b3 if not x["flag"]]
coverage = len(answered) / len(b3)
answered_acc = sum(x["correct"] for x in answered) / len(answered)
answered_hall = sum(not x["gold_support"] for x in answered) / len(answered)
full_acc = sum(x["correct"] for x in b3 if not x["flag"]) / len(b3)
print(f"coverage={coverage:.3f} answered_acc={answered_acc:.3f} "
      f"answered_hallucination={answered_hall:.3f} full_acc_with_abstain_wrong={full_acc:.3f}")
