"""Generate (and optionally execute) the five notebooks.  Usage: python scripts/build_notebooks.py [--execute] [nb01 nb02 ...]"""
import importlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from nb_tools import write_notebook, execute_notebook

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"nb01": "01_dataset_analysis", "nb02": "02_qubo_formulation", "nb03": "03_qaoa_implementation",
         "nb04": "04_experimental_comparison", "nb05": "05_results_and_discussion"}

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run = "--execute" in sys.argv
    log_path = ROOT / "results" / "experiment_logs" / "notebook_execution.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for key in (args or NAMES):
        mod = importlib.import_module(key)
        path = ROOT / "notebooks" / f"{NAMES[key]}.ipynb"
        write_notebook(path, mod.cells())
        print("written", path.name)
        if run:
            info = execute_notebook(path)
            log[path.name] = {**info, "executed_by": "scripts/nb_tools.py custom executor (no Jupyter kernel available)",
                              "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
            print("executed", info)
            log_path.write_text(json.dumps(log, indent=1))
