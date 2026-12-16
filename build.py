"""Rebuild the self-contained web app and runnable Colab notebook."""
import json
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


def notebook():
    source = read("train.py").split('if __name__')[0]
    sections = [
        ("# TDS 2026 · Personal score forecast\n**Pranay Balsana** scored 15 in each of the first two rounds. "
         "Run all cells in order. NumPy is the only dependency.\n\n"
         "## 1. Synthetic data and inputs\nML-Points-TDS-26.csv contains 18 matching Round 1 and Round 2 pairs "
         "and no later scores. Only the selected student's scores are included here. "
         "The simulated starting level is uniform over the observed range. "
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
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata={"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}})


if __name__ == "__main__":
    report = train.fit()
    for item in report["reg"] + report["cls"]:
        del item["pred"]  # Browser must infer the predictions from the fitted models.
    html = read("page.html").replace("/*STYLES*/", read("style.css")).replace(
        "/*SCRIPT*/", read("app.js")).replace("/*DATA*/", json.dumps(report, allow_nan=False))
    (base / "index.html").write_text(html, encoding="utf-8")
    (base / "Roundwise.ipynb").write_text(json.dumps(notebook(), indent=1, ensure_ascii=False), encoding="utf-8")
