# Freight Rate Prediction Challenge

The model is a ridge regression plus boosted trees, tested by time order.
The report is in `outputs/Freight_Rate_Report.docx` (a PDF copy is in the same folder).

## How to run
```bash
python -m pip install -r requirements.txt
python run_validation.py
python run_pipeline.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
Optional, to rebuild the figures: `python make_figures.py`

What each step does:
- `run_validation.py` runs three tests by time order and writes `outputs/cv_results.csv`.
- `run_pipeline.py` trains on all labeled data, writes `validation_predictions.csv` and fills in `data/december_chart_inputs.csv`.
- `score.py` checks both files and makes `scorer_results/candidate_december.png`.

The data files are in the `data` folder.

## Approach
- The training data is January to October. The validation data is November and December. So I test by time: each test trains on earlier months and predicts the next two months.
- Cleaning: about 1.4% of rates are wrong and are left out of training. Negative weights are made positive. Missing weights and market index values are filled in. Each route uses its usual distance.
- Model (`freight.py`): a ridge model uses distance, equipment, weight, market index, quote signal and a trend over time. Boosted trees then learn route, weight and equipment effects.
- December chart: the market index and quote signal come from the daily averages in `validation.csv`. No rates are used.
