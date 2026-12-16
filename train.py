"""Roundwise training and evaluation. Only NumPy is required."""
import numpy as np

NAME = "Pranay Balsana"
SOURCE = "ML-Points-TDS-26 (1).csv"
ACTUAL = [80, 0]  # The CSV reports an average of 40, confirming the zero counts.
LABELS = ["Low", "Average", "High"]
BOUNDS = (0, 100)  # Observed CSV range, assumed here for simulation.


def category(average):
    return np.searchsorted([60, 80], average, side="right")


def synthetic():
    # One independent five-round trajectory per simulated student.
    rng = np.random.default_rng(2026)
    level = rng.uniform(*BOUNDS, (4000, 1))
    pace = rng.normal(1.5, 2.5, (4000, 1))
    noise = rng.normal(0, 8, (4000, 5))
    return np.rint(np.clip(level + pace * np.arange(5) + noise, *BOUNDS))


def features(first_two):
    return np.column_stack([first_two.mean(axis=1), first_two[:, 1] - first_two[:, 0]])


def design(x):
    return np.column_stack((np.ones(len(x)), x))


def logistic(x, y):
    # Multinomial logistic regression via full-batch gradient descent.
    a = design(x)
    weights = np.zeros((3, 3))
    for _ in range(2000):
        logits = a @ weights
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        weights -= .6 * a.T @ (p - y) / len(a)
    return weights


def tree(x, y, depth=5, min_leaf=40):
    """CART. For one-hot targets, squared-error impurity equals Gini impurity."""
    n = len(x)
    if depth == 0 or n < 2 * min_leaf or np.all(y == y[0]):
        return y.mean(axis=0).tolist()
    best = None
    for col in range(x.shape[1]):
        order = x[:, col].argsort(kind="stable")
        a = x[order, col]
        k = np.flatnonzero(a[1:] > a[:-1]) + 1
        k = k[(k >= min_leaf) & (n - k >= min_leaf)]
        if not len(k):
            continue
        sums = y[order].cumsum(axis=0)
        left = sums[k-1]
        right = sums[-1] - left
        # The sum of squared observations is constant across splits.
        gain = (left**2).sum(axis=1)/k + (right**2).sum(axis=1)/(n-k)
        j = gain.argmax()
        if best is None or gain[j] > best[0]:
            best = gain[j], col, float((a[k[j]-1] + a[k[j]]) / 2)
    if best is None:
        return y.mean(axis=0).tolist()
    _, col, cut = best
    mask = x[:, col] <= cut
    return dict(col=col, cut=cut, left=tree(x[mask], y[mask], depth-1, min_leaf),
                right=tree(x[~mask], y[~mask], depth-1, min_leaf))


def predict(model, x):
    if isinstance(model, list):
        return design(x) @ np.array(model)

    def walk(row):
        node = model
        while isinstance(node, dict):
            node = node["left" if row[node["col"]] <= node["cut"] else "right"]
        return node
    return np.array([walk(row) for row in x])


def reg_metrics(y, pred):
    error = pred - y
    mse = (error**2).mean()
    r2 = 1 - (error**2).sum(axis=0) / ((y - y.mean(axis=0))**2).sum(axis=0)
    return [float(abs(error).mean()), float(mse), float(np.sqrt(mse)), float(r2.mean())]


def cls_metrics(y, pred):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tp = cm.diagonal()
    precision = tp / cm.sum(axis=0).clip(min=1)
    recall = tp / cm.sum(axis=1).clip(min=1)
    f1 = 2 * tp / (cm.sum(axis=0) + cm.sum(axis=1)).clip(min=1)
    return [float(v) for v in (tp.sum()/len(y), precision.mean(), recall.mean(), f1.mean())], cm.tolist()


def fit():
    scores = synthetic()
    train, val, test = slice(0, 2800), slice(2800, 3400), slice(3400, 4000)
    raw = features(scores[:, :2])
    center, scale = raw[train].mean(axis=0), raw[train].std(axis=0)
    x = (raw - center) / scale
    target = scores[:, 2:]
    classes = category(scores.mean(axis=1))
    encoded = np.eye(3)[classes]
    person = (features(np.array([ACTUAL])) - center) / scale
    reg = [
        dict(name="Linear regression", model=np.linalg.lstsq(design(x[train]), target[train], rcond=None)[0].tolist()),
        dict(name="Decision tree", model=tree(x[train], target[train])),
    ]
    cls = [
        dict(name="Logistic regression", model=logistic(x[train], encoded[train]).tolist()),
        dict(name="Decision tree", model=tree(x[train], encoded[train])),
    ]
    for item in reg:
        p = np.clip(predict(item["model"], x[val]), *BOUNDS)
        item["val"] = reg_metrics(target[val], p)[2]
    for item in cls:
        p = predict(item["model"], x[val]).argmax(axis=1)
        item["val"] = cls_metrics(classes[val], p)[0][3]
    ri = int(np.argmin([r["val"] for r in reg]))
    ci = int(np.argmax([c["val"] for c in cls]))

    # Model selection is complete before any test scores are evaluated.
    for item in reg:
        p = np.clip(predict(item["model"], x[test]), *BOUNDS)
        item["metrics"] = reg_metrics(target[test], p)
        item["pred"] = np.clip(predict(item["model"], person)[0], *BOUNDS).tolist()
    for item in cls:
        p = predict(item["model"], x[test]).argmax(axis=1)
        item["metrics"], item["matrix"] = cls_metrics(classes[test], p)
        item["pred"] = LABELS[predict(item["model"], person)[0].argmax()]
    return dict(center=center.tolist(), scale=scale.tolist(), reg=reg, cls=cls,
                source=SOURCE, largestDrop=int(-raw[train, 1].min()),
                regIndex=ri, clsIndex=ci, name=NAME, actual=ACTUAL, bounds=BOUNDS)


def summarize(report):
    for key, fields in [("reg", "MAE, MSE, RMSE, R²"), ("cls", "Accuracy, macro precision, recall, F1")]:
        print("\nTest results:", fields)
        for i, item in enumerate(report[key]):
            print(item["name"], np.round(item["metrics"], 4),
                  "(selected)" if i == report[key+"Index"] else "")
            if "matrix" in item:
                print("Actual rows / predicted columns: Low, Average, High")
                print(np.array(item["matrix"]))
    pred = report["reg"][report["regIndex"]]["pred"]
    print("\n", report["name"], report["actual"])
    print("Current average", np.mean(report["actual"]))
    print("Rounds 3–5", np.round(pred, 2))
    print("Five-round average", round(np.mean(report["actual"] + pred), 2))
    print("Predicted category", report["cls"][report["clsIndex"]]["pred"])
    drop = report["actual"][0] - report["actual"][1]
    if drop > report["largestDrop"]:
        print(f"The {drop}-point drop exceeds the largest training drop of {report['largestDrop']} points.")


if __name__ == "__main__":
    summarize(fit())
