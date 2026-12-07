# Predicting Network Latency Breaches During Online Examinations

An end-to-end MLOps coursework project using synthetic network telemetry.

## 1. Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Generate datasets
```powershell
python src/generate_data.py
```
Creates V1 (800 rows, seed 42) and V2 (400 rows, seed 43).

## 3. Train, compare, evaluate and register
```powershell
python src/train.py
```
This makes fixed 60/20/20 splits (random_state=21), builds reusable feature-store CSVs, compares three classifiers, tunes Random Forest using training data and validation macro-F1, evaluates the selected model and Logistic Regression baseline on locked V1/V2/pooled test sets, saves the fitted pipeline, logs runs to MLflow and attempts model registration.

## 4. View MLflow
```powershell
mlflow ui --backend-store-uri ./mlruns
```
Open http://127.0.0.1:5000.

## 5. Run automated workflow
```powershell
python prefect_flow.py
```
The Prefect flow runs data generation followed by model training/evaluation.

## 6. Start API (after training)
```powershell
uvicorn api.main:app --reload
```
Health: http://127.0.0.1:8000/health

## 7. Test API without Swagger UI
Use PowerShell in a second terminal:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"record_id":"DEMO_1","concurrent_sessions":850,"uplink_utilization":92,"available_capacity":250,"packet_loss":6.5,"background_traffic":260,"access_point_load":90,"redundancy_available":0,"exam_session":1}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"record_id":"DEMO_2","concurrent_sessions":100,"uplink_utilization":20,"available_capacity":900,"packet_loss":0.2,"background_traffic":20,"access_point_load":15,"redundancy_available":1,"exam_session":0}'
# Invalid request: packet loss outside [0,8]
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"record_id":"BAD_1","concurrent_sessions":100,"uplink_utilization":20,"available_capacity":900,"packet_loss":9,"background_traffic":20,"access_point_load":15,"redundancy_available":1,"exam_session":0}'
```

## 8. CSV batch prediction
```powershell
python predict.py --input data/raw/network_v1.csv --output reports/predictions.csv
```
Output columns: `record_id,prediction`.

## 9. Tests
```powershell
pytest -q
```

## 10. GitHub
Create an empty GitHub repository, then:
```powershell
git init
git add .
git commit -m "Initial network latency MLOps implementation"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

## Notes
- `record_id` is excluded from model inputs.
- Target and simulation noise are never used as features.
- Feature engineering is deterministic and shared by training and inference.
- The test partitions are not used for selection or tuning.
- Keep the final model frozen after the final evaluation.
- `mlruns/` may be large; for a clean GitHub submission, preserve exported evidence and use `.gitignore` to avoid committing unnecessary temporary files if repository size becomes an issue.
