# Financial Time Series Forecasting

ISE 541 group project • Fall 2026

Compare ARIMA, VAR and univariate/multivariate LSTM forecasts of DGS10 (US 10-year Treasury yield), VIX and NASDAQ. Includes the original common-data protocol, chronological splits, model code, saved predictions and evaluation tables. The neural-network contribution is represented by B_lstm.py and associated analysis; statistical models are part of the group study.

## Evaluation

1,246 complete observations: 872 training, 187 validation and 187 test. Three-step forecasts use a common observation calendar. Model selection uses validation DGS10 h=3 RMSE; testing uses fixed parameters and preprocessing.

The final report records DGS10 h=3 RMSE 0.065061 for multivariate LSTM versus 0.066434 for naive (~2.07% lower). This is a small descriptive difference, not an established significant gain. Multivariate LSTM does not beat naive for VIX and NASDAQ at the same horizon.

## Run

Use an isolated Python 3.11 environment. From this directory:

```bash
pip install -r requirements.txt
python verify_protocol.py
python 03_compare_results.py
```

For neural-network retraining install requirements_lstm.txt, then run B_lstm.py and B_lstm_analysis.py. For statistical modeling, use A_statistics.ipynb and requirements_statistics_environment.txt. Training can be expensive. Saved comparison tables in results/test can be read without retraining. Notebook outputs were cleared for publication; original computed CSV artifacts are retained. Model binaries are excluded; checks requiring those models need retraining.

## Limitations

One seed and one chronological holdout, complete-case calendar gaps, remaining residual dependence and weak candidate separation limit generalization. Source series IDs and frozen data hashes are recorded in protocol.json. Original source data are included for reproducibility; source-provider terms continue to apply.


[Download source and evidence package](financial-forecasting.zip)

[Browse LSTM notebook](financial_lstm.ipynb) · [Browse statistical models](financial_statistics.ipynb)
