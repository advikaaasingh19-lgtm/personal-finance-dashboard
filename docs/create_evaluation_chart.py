
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "evaluation" / "results" / "evaluation_results.json"
OUTPUT_FILE = ROOT / "docs" / "evaluation_results.png"

with open(RESULTS_FILE, "r", encoding="utf-8") as f:
    results = json.load(f)

# Metrics are stored inside the nested "metrics" object.
metrics = results["metrics"]

labels = [
    "Analytics\npass rate",
    "Numerical\naccuracy",
    "RAG Hit@1",
    "RAG Hit@3",
    "Unit tests\npass rate"
]

values = [
    metrics["analytics_passed"] / metrics["analytics_questions"] * 100,
    metrics["numerical_accuracy"],
    metrics["rag_hit_rate_at_1"],
    metrics["rag_hit_rate_at_3"],
    100  # Based on the verified pytest run: 9/9 passed.
]

fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.bar(labels, values)

ax.set_title("FinPilot-AI Evaluation Results", fontsize=15, fontweight="bold")
ax.set_ylabel("Success Rate (%)")
ax.set_ylim(0, 115)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 2,
        f"{value:.1f}%",
        ha="center",
        fontweight="bold"
    )

fig.text(
    0.5, 0.01,
    "Synthetic demo data | 2-document RAG corpus | Gemini live tool-call evaluation disabled",
    ha="center",
    fontsize=8
)

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
plt.close()

print(f"Chart saved successfully: {OUTPUT_FILE}")
