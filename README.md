# NetSentry AI
### Machine Learning-Based Network Intrusion Detection System

GUI app: explore CIC-IDS2017 CSV files, train four models (Logistic Regression, Decision Tree,
Random Forest, KNN), detect malicious traffic, keep history and export reports.

## Run (Windows 11)
Install Python 3.11+ (tick "Add python.exe to PATH"), then double-click `run.bat`.
The first run needs internet and takes a few minutes. The app opens in your browser.

Manual way (PowerShell, inside this folder):

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

## Use
1. Dataset Explorer: upload CSV, press Load dataset.
2. Models & Training: choose binary or multiclass, press Train models.
3. Intrusion Detection: upload another CSV or test one record.
4. Detection History and Security Reports: search and export.

## Test each page
| Page | Check |
|---|---|
| Overview | Empty at first; fills after detection |
| Dataset Explorer | Row count matches your file (or says it sampled) |
| Traffic Analysis | Missing columns show a note, no crash |
| Models & Training | Four rows of metrics and a confusion matrix |
| Detection | Remove a feature column from a CSV: you get a clear error |
| History | Records remain after closing and reopening the app |
| Reports | CSV and PDF download |

## Notes
- Models are saved in `models/`, history in `data/history.db`.
- Only load model files that you created: joblib files can run code.
- Train on one set of days and detect on a different file for an honest demonstration.
- Port numbers are excluded by default because models can memorise them.
- Protocol and source port exist only in the `GeneratedLabelledFlows` version of CIC-IDS2017.
