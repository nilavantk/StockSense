# StockSense

StockSense is a small inventory and demand-planning dashboard. Upload sales and stock CSVs to review recent sales patterns and get reorder recommendations.

## Live app

- **Frontend (Vercel):** [stock-sense-theta-nine.vercel.app](https://stock-sense-theta-nine.vercel.app/)
- **Backend API (Render):** [stocksense-sfjg.onrender.com](https://stocksense-sfjg.onrender.com)
- **Interactive API docs:** [OpenAPI / Swagger UI](https://stocksense-sfjg.onrender.com/docs)

For the deployed frontend to call the deployed backend, set `VITE_API_URL` to `https://stocksense-sfjg.onrender.com` in Vercel and set `FRONTEND_URL` to `https://stock-sense-theta-nine.vercel.app` in Render.

## Features

- Upload sales history (`sample.csv`) and stock / lead-time data (`stock.csv`). Backend validation errors are shown in the frontend.
- View monthly quantity trends, top products, and lowest sellers.
- Review reorder recommendations with forecast, reorder point, and stock status.
- Approve, edit, or reject reorder suggestions in the browser, then export approved orders as CSV. These decisions are frontend state; they are not sent back to the API.
- Explore the top ten non-overlapping “Frequently bought together” rules by lift.
- Compare moving-average, naive, and LightGBM forecasts with the offline backtest scripts.

## Tech stack

- **Frontend:** React, Vite, Recharts, lucide-react
- **Backend:** Python, FastAPI, pandas, Uvicorn
- **Association rules:** mlxtend FP-Growth with sparse transaction input
- **Forecast experiments:** pandas, NumPy, LightGBM
- **Containers:** Docker Compose, nginx

## Prepare the data

Download Online Retail II from the UCI Machine Learning Repository, place
`online_retail_II.xlsx` in the project root, then run:

```powershell
python -m pip install -r requirements.txt
python preprocess.py
```

## Run locally

Start the backend in one PowerShell window from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

The API runs at `http://127.0.0.1:8000`; the interactive docs are at `http://127.0.0.1:8000/docs`.

Start the frontend in a second PowerShell window:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open the Vite URL shown in the terminal, usually `http://localhost:5173`. `frontend/.env` can set `VITE_API_URL`; its default is `http://127.0.0.1:8000`. The backend allows both Vite localhost origins by default. To allow another frontend origin, set `FRONTEND_URL` before starting the backend.

Upload `sample.csv` as sales data and `stock.csv` as stock data. The backend stores uploads in memory, so upload both again after restarting it.

## Run with Docker

> The Docker setup is on the `feature/docker` branch: `git checkout feature/docker`

With Docker Desktop running, start both services from the repository root:

```powershell
docker compose up --build
```

- Frontend: `http://localhost:8080`
- Backend API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

Compose builds the Vite app with `VITE_API_URL=http://localhost:8000` and configures backend CORS with `FRONTEND_URL=http://localhost:8080`. Override either build/runtime value in the Compose environment if using different public origins. Stop the services with `docker compose down`.

## API endpoints (Postman)

The API base URL is `http://127.0.0.1:8000` locally or `https://stocksense-sfjg.onrender.com` on Render. For file uploads in Postman, choose **Body → form-data**, use the key `file`, set its type to **File**, and select a CSV. Let Postman set the multipart content type.

| Method | Endpoint           | Use                                                                                                                                            |
| ------ | ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/`                | Check that the API is running.                                                                                                                 |
| `POST` | `/upload`          | Upload sales CSV. Requires `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`, and `Revenue`. |
| `POST` | `/upload-stock`    | Upload stock CSV. Requires `StockCode`, `CurrentStock`, and `LeadTimeWeeks`.                                                                   |
| `GET`  | `/monthly-trend`   | Monthly quantity and revenue totals; requires a sales upload.                                                                                  |
| `GET`  | `/top-products`    | Top ten products by quantity; requires a sales upload.                                                                                         |
| `GET`  | `/slow-products`   | Lowest ten products by quantity; requires a sales upload.                                                                                      |
| `GET`  | `/reorder`         | Reorder status and suggested quantity; requires both sales and stock uploads.                                                                  |
| `GET`  | `/bought-together` | Association rules mined from the committed `rules.csv`.                                                                                        |

Useful Postman sequence: upload sales, upload stock, then request `/monthly-trend`, `/reorder`, and `/bought-together`.

## Forecast backtest results

The table reports the existing 160 product-week backtest predictions. Lower values are better for each metric.

| Forecast          |    MAE |     RMSE |   WAPE | Notes                                                                           |
| ----------------- | -----: | -------: | -----: | ------------------------------------------------------------------------------- |
| Moving average    | 474.54 |   803.08 | 52.91% | Used by the backend reorder logic.                                              |
| Naive (last week) | 596.12 |   998.58 | 66.47% | Baseline.                                                                       |
| LightGBM v1       | 658.35 | 1,137.98 | 73.41% | First LightGBM experiment.                                                      |
| LightGBM v2       | 468.72 |   876.04 | 52.26% | Second attempt; settings selected using the eight weeks before the test period. |

The moving average remains in the backend because it is the existing, simpler forecast and the LightGBM results are offline experiments. V2 had slightly lower MAE and WAPE, but higher RMSE than the moving average; it did not improve all three metrics. The LightGBM scripts do not change API forecasting behavior.

Run the backtests from the repository root:

```powershell
python backtest.py
python train_lgbm.py
python train_lgbm_v2.py
```

V2 reads `lgbm_results.csv` for its v1 comparison and writes `lgbm_v2_results.csv`.

## Frequently bought together rules

`mine_rules.py` reads `clean_sales.csv`, keeps the 500 products with the most distinct invoices, and runs sparse FP-Growth with minimum support `0.01` and maximum itemset length `3`. Rules with lift at or below `1` are discarded. The generated `rules.csv` is committed and included in the backend Docker image. Rules are mined from the full historical dataset, not only the 20 products in the uploaded sample.

To regenerate them:

```powershell
python mine_rules.py
```

## Limitations

- `stock.csv` contains simulated stock and lead-time values; recommendations depend on the accuracy of those inputs.
- The provided sales sample covers 20 products, so dashboard sales and reorder views reflect that sample when it is uploaded.
- Uploaded sales and stock data are held in backend memory and are lost when the backend restarts.
- Bought-together rules come from the full historical dataset and are served from `rules.csv`; uploading a different sales CSV does not recalculate those rules.
- Backtest metrics describe the supplied historical test window and should not be treated as a guarantee of future forecast accuracy.

## Dataset and related work

- **Dataset:** Online Retail II, UCI Machine Learning Repository, licensed under CC BY 4.0.
- **Related papers:** Mohanty et al. (IC-CGU 2025); Varshini & Murugachandravel (ICETM 2025).
