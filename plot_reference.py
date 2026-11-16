"""Render the paper figures from frozen summaries, without running estimators."""
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

import plot_precision_scan as plotting


def main():
    plotting.SOURCE = ROOT / "reference" / "summary"
    overview, theory = plotting.load_data()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "output" / "reference_figures" / stamp
    output.mkdir(parents=True, exist_ok=False)
    with plotting.plt.rc_context(plotting.STYLE):
        plotting.plot_nees(overview, theory, output)
        plotting.plot_nll(overview, output)
    print(f"Figures rendered from frozen reference summaries: {output}")
    print("No observations or estimator outputs were regenerated.")


if __name__ == "__main__":
    main()
