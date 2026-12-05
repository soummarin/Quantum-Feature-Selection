"""Static + execution-artifact verification. Exit code 1 if anything is wrong."""
import importlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
bad = []
for m in ("data_loader", "preprocessing", "feature_selection", "qubo_model", "qaoa_optimizer", "classical_baselines",
          "evaluation", "visualization", "experiment", "sweeps", "qiskit_backend"):
    try:
        importlib.import_module(f"src.{m}")
    except Exception as e:
        bad.append(f"import src.{m}: {e}")
n_fig = 0
for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = json.loads(nb_path.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    unexec = [i for i, c in enumerate(code) if c.get("execution_count") is None]
    errs = [i for i, c in enumerate(code) for o in c["outputs"] if o["output_type"] == "error"]
    figs = sum(o["output_type"] == "display_data" for c in code for o in c["outputs"])
    n_fig += figs
    print(f"{nb_path.name:34s} code cells {len(code):2d} | unexecuted {len(unexec)} | errors {len(errs)} | embedded figures {figs}")
    if unexec or errs:
        bad.append(f"{nb_path.name}: unexecuted={unexec} errors={errs}")
figs = sorted((ROOT / "results" / "figures").glob("*.png"))
tabs = sorted((ROOT / "results" / "tables").glob("*.csv"))
print(f"figures on disk: {len(figs)} | tables on disk: {len(tabs)}")
if len(figs) < 20 or len(tabs) < 20:
    bad.append("too few result files")
print("VERIFICATION", "FAILED:\n  " + "\n  ".join(bad) if bad else "PASSED")
sys.exit(1 if bad else 0)
