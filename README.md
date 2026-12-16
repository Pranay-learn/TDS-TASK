# Roundwise

Personal TDS 2026 Round 3 score forecast for Pranay Balsana.

Open **index.html** directly in a browser. The file contains the dashboard, trained models, test metrics and simulator. It works offline. The **Models** tab compares all four models. **Methodology** gives the assumptions and evaluation procedure.

## Reproduce the results

Open **Roundwise.ipynb** in Colab and run the cells in order. It includes the training code, so the original CSV is unnecessary. To reproduce locally, use Python 3.12 with NumPy 2.3.5.

```sh
python -m pip install numpy==2.3.5
python train.py
python -m unittest -v
python build.py
```

Edit `train.py`, `page.html`, `app.js` and `style.css` as needed. Running `build.py` regenerates both `index.html` and `Roundwise.ipynb`. The browser computes the forecasts from model parameters and the two actual scores.

For optional end-to-end testing, use Node.js, Playwright and Microsoft Edge. With Playwright installed and Python on PATH, run `node tests/browser.cjs` from the project root. The test writes screenshots to `tmp/`. Set the PYTHON environment variable to select a specific interpreter.

## Data and limits

The only personal inputs are Pranay's scores of 80 and 0 from ML-Points-TDS-26 (1).csv. The recorded average of 40 includes the zero. The CSV contains no later rounds. All 4,000 five-round training, validation and test trajectories are simulated. The simulation assumes an average gain of 1.5 points per round and bounds of 0 and 100 based on the observed range. Neither assumption is a known challenge rule.

The largest Round 1 to Round 2 drop in the synthetic training set is 37 points. The actual drop of 80 points is outside this range, so the personal forecast is particularly uncertain.

Select the regressor with the lowest validation RMSE and the classifier with the highest validation macro F1. The test split stays separate. Test results describe the synthetic distribution only. With different assumptions the forecast can change considerably.

## Sharing after review

The single `index.html` file can be hosted as a static website. The notebook can be shared separately through Colab. Both contain Pranay's name and scores. The original class CSV is excluded. No public deployment or submission is needed for local review.
