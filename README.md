# StockSense

## Run the API

From the project root, create/activate a virtual environment if desired, install the Python dependencies, then start FastAPI:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

The API runs at `http://127.0.0.1:8000` and its interactive docs are at `http://127.0.0.1:8000/docs`.

## Run the frontend

Open a second PowerShell window:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Vite prints the frontend URL (normally `http://localhost:5173`). The frontend reads the API base URL from `VITE_API_URL` in `frontend/.env`; the supplied example points to `http://127.0.0.1:8000`.

In StockSense, upload `sample.csv` as Sales data and `stock.csv` as Stock data. The backend keeps uploaded data in memory, so upload both again after restarting the API.

## Run the LightGBM backtest

From the project root, install the requirements (including LightGBM), then run:

```powershell
python -m pip install -r requirements.txt
python train_lgbm.py
```

The script uses the same 8 test weeks and 160 product-week predictions as `backtest.py`, prints LightGBM, moving-average, and naive metrics, and writes `lgbm_results.csv` in the project root. It does not change the API.

## Run the scaled LightGBM v2 experiment

Run the v1 script first if `lgbm_results.csv` does not already exist, then run from the project root:

```powershell
python train_lgbm.py
python train_lgbm_v2.py
```

V2 selects its objective, tree count, and learning rate using the 8 weeks immediately before the test period. It then makes the 160 test predictions once, compares them with v1 and the two baselines, and writes `lgbm_v2_results.csv`.
