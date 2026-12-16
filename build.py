"""Rebuild the self-contained web app and runnable Colab notebook."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import train

base = Path(__file__).resolve().parent


def read(name):
    return (base / name).read_text(encoding="utf-8")


def cell(kind, text, index):
    result = dict(cell_type=kind, source=text.splitlines(True), metadata={}, id=f"roundwise-{index}")
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook(report):
    source = read("train.py").split('if __name__')[0]
    r1, r2 = report["actual"]
    pred = report["reg"][report["regIndex"]]["pred"]
    category = report["cls"][report["clsIndex"]]["pred"]
    mean = (r1 + r2 + sum(pred)) / 5
    sections = [
        (f"# TDS 2026 · Personal score forecast\n**{report['name']}** scored {r1} in Round 1 and {r2} in Round 2. "
         f"The current average is {(r1+r2)/2:g}. The model predicts **{pred[0]:.2f} points for Round 3** "
         f"and a five-round average of **{mean:.2f}**. The classifier predicts **{category}**.\n\n"
         f"The {r1-r2}-point drop exceeds the largest drop in the synthetic training set "
         f"({report['largestDrop']} points), making these predictions especially uncertain.\n\n"
         "Run all cells in order. NumPy is the only dependency.\n\n"
         f"## 1. Synthetic data and inputs\n{report['source']} contains 18 students' first two scores "
         "and no later scores. Only the selected student's scores are included here. "
         "The simulated starting level is uniform over the observed range of 0 to 100. "
         "We assume individual rates of change with mean +1.5 points per round and SD 2.5, "
         "plus independent noise with SD 8. These are assumptions. Synthetic performance does not establish real accuracy.", None),
        ("## 2. Model definitions\nFit ordinary least squares for three targets and softmax regression for three categories. "
         "Both decision trees use recursive binary splits with a minimum of 40 records per leaf and depth limit 5. "
         "The selected classifier estimates the category independently of the score model.", "def logistic"),
        ("## 3. Metrics\nPool regression errors across rounds and average per-round R². "
         "Compute macro precision, recall and F1 across Low (<60), Average (60 to below 80) and High (80 or higher).", "def reg_metrics"),
        ("## 4. Training and evaluation\nUse only the first two rounds' mean and change. "
         "Fit standardization on the 2,800 training rows. Choose lowest RMSE and highest macro F1 on 600 validation rows. "
         "Report the metrics on 600 separate test rows. Each student belongs to one split.", "def fit"),
        ("## 5. Personal predictions\nCombine actual and unrounded predicted points with equal weight across five rounds. "
         "The class reflects the classifier's prediction of the final performance band.", "def summarize"),
    ]
    starts = [source.index(marker) if marker else 0 for _, marker in sections] + [len(source)]
    cells = []
    for i, (title, _) in enumerate(sections):
        code = source[starts[i]:starts[i+1]].strip()
        if i == len(sections)-1:
            code += "\n\nreport = fit()\nsummarize(report)"
        cells.extend([cell("markdown", title, 2*i), cell("code", code, 2*i+1)])
        cells[-1]["execution_count"] = i+1
    output = StringIO()
    with redirect_stdout(output):
        train.summarize(report)
    cells[-1]["outputs"] = [dict(output_type="stream", name="stdout", text=output.getvalue().splitlines(True))]
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata={"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}})


if __name__ == "__main__":
    report = train.fit()
    (base / "Roundwise.ipynb").write_text(json.dumps(notebook(report), indent=1, ensure_ascii=False), encoding="utf-8")
    for item in report["reg"] + report["cls"]:
        del item["pred"]  # Browser must infer the predictions from the fitted models.
    html = read("page.html").replace("/*STYLES*/", read("style.css")).replace(
        "/*SCRIPT*/", read("app.js")).replace("/*DATA*/", json.dumps(report, allow_nan=False))
    (base / "index.html").write_text(html, encoding="utf-8")
