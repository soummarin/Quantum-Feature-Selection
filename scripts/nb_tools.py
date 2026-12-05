"""Minimal notebook builder + executor (nbformat 4.5 JSON), used because Jupyter / nbformat /
ipykernel were NOT installable in the sandbox where the project was generated.

Executor semantics: code cells run sequentially in ONE shared namespace via exec(); stdout/stderr
are captured; the value of a trailing expression is stored as execute_result (with an HTML
rendering for pandas objects); every open matplotlib figure is stored as image/png display_data.
Any exception aborts the run (nothing is swallowed). The produced files are ordinary .ipynb files;
re-running them with `jupyter nbconvert --execute` is expected to give equivalent results.
"""
import ast, base64, contextlib, io, json, os, sys, time, traceback
from pathlib import Path


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


def write_notebook(path, cells):
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": sys.version.split()[0]}}}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:03d}"
    Path(path).write_text(json.dumps(nb, indent=1, ensure_ascii=False))


def _stream(name, text):
    return {"output_type": "stream", "name": name, "text": text.splitlines(True)}


def execute_notebook(path, workdir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = Path(path)
    nb = json.loads(path.read_text())
    old = os.getcwd()
    os.chdir(workdir or path.parent)
    ns = {"__name__": "__main__"}
    count, t_total = 0, time.perf_counter()
    try:
        for ci, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            cell["execution_count"] = count
            cell["outputs"] = []
            src = "".join(cell["source"])
            tree = ast.parse(src)
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            out, err = io.StringIO(), io.StringIO()
            value = None
            t0 = time.perf_counter()
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    exec(compile(tree, f"<cell {ci}>", "exec"), ns)
                    if last is not None:
                        value = eval(compile(last, f"<cell {ci}>", "eval"), ns)
            except Exception:
                tb = traceback.format_exc()
                cell["outputs"].append({"output_type": "error", "ename": "Error", "evalue": tb.splitlines()[-1],
                                        "traceback": tb.splitlines()})
                path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
                raise RuntimeError(f"{path.name}: cell {ci} failed\n{tb}")
            if out.getvalue():
                cell["outputs"].append(_stream("stdout", out.getvalue()))
            if err.getvalue():
                cell["outputs"].append(_stream("stderr", err.getvalue()))
            if value is not None:
                data = {"text/plain": repr(value).splitlines(True)}
                if hasattr(value, "_repr_html_"):
                    data["text/html"] = value._repr_html_().splitlines(True)
                cell["outputs"].append({"output_type": "execute_result", "execution_count": count,
                                        "metadata": {}, "data": data})
            for num in plt.get_fignums():
                buf = io.BytesIO()
                plt.figure(num).savefig(buf, format="png", bbox_inches="tight", dpi=110)
                cell["outputs"].append({"output_type": "display_data", "metadata": {},
                                        "data": {"image/png": base64.b64encode(buf.getvalue()).decode(),
                                                 "text/plain": ["<Figure>"]}})
            plt.close("all")
            cell["metadata"]["exec_seconds"] = round(time.perf_counter() - t0, 2)
    finally:
        os.chdir(old)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    return {"notebook": path.name, "code_cells": count, "seconds": round(time.perf_counter() - t_total, 1)}
