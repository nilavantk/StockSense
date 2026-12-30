from io import BytesIO
from math import ceil, sqrt
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


REQUIRED_COLUMNS = {
    "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
    "Price", "Customer ID", "Country", "Revenue",
}
sales_data: pd.DataFrame | None = None
stock_data: pd.DataFrame | None = None

app = FastAPI(title="StockSense API", version="1.0.0")
frontend_url = os.getenv("FRONTEND_URL", "").strip().rstrip("/")
allowed_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
if frontend_url and frontend_url not in allowed_origins:
    allowed_origins.append(frontend_url)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
RULES_PATH = Path(__file__).resolve().parent.parent / "rules.csv"


@app.get("/")
def root():
    return {"message": "StockSense API is running"}


@app.post("/upload")
async def upload_sales(file: UploadFile = File(...)):
    global sales_data
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a .csv file.")

    contents = await file.read()
    try:
        uploaded = pd.read_csv(BytesIO(contents), dtype={"Invoice": "string", "StockCode": "string"})
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc

    missing = sorted(REQUIRED_COLUMNS - set(uploaded.columns))
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {', '.join(missing)}",
        )
    if uploaded.empty:
        raise HTTPException(status_code=400, detail="CSV has a header but no sales rows.")

    uploaded["Quantity"] = pd.to_numeric(uploaded["Quantity"], errors="coerce")
    uploaded["Revenue"] = pd.to_numeric(uploaded["Revenue"], errors="coerce")
    uploaded["InvoiceDate"] = pd.to_datetime(uploaded["InvoiceDate"], errors="coerce")
    if uploaded[["Quantity", "Revenue", "InvoiceDate"]].isna().any().any():
        raise HTTPException(
            status_code=400,
            detail="Quantity, Revenue, and InvoiceDate must contain valid values on every row.",
        )

    sales_data = uploaded
    return {"message": "Sales uploaded", "rows": len(sales_data)}


@app.post("/upload-stock")
async def upload_stock(file: UploadFile = File(...)):
    global stock_data
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a .csv file.")
    try:
        uploaded = pd.read_csv(BytesIO(await file.read()), dtype={"StockCode": "string"})
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc

    required = {"StockCode", "CurrentStock", "LeadTimeWeeks"}
    missing = sorted(required - set(uploaded.columns))
    if missing:
        raise HTTPException(status_code=400, detail=f"Stock CSV is missing required columns: {', '.join(missing)}")
    if uploaded.empty:
        raise HTTPException(status_code=400, detail="Stock CSV has a header but no stock rows.")

    uploaded["CurrentStock"] = pd.to_numeric(uploaded["CurrentStock"], errors="coerce")
    uploaded["LeadTimeWeeks"] = pd.to_numeric(uploaded["LeadTimeWeeks"], errors="coerce")
    if uploaded[["StockCode", "CurrentStock", "LeadTimeWeeks"]].isna().any().any():
        raise HTTPException(status_code=400, detail="StockCode, CurrentStock, and LeadTimeWeeks must be present and valid.")
    if (uploaded["CurrentStock"] < 0).any() or (uploaded["LeadTimeWeeks"] <= 0).any():
        raise HTTPException(status_code=400, detail="CurrentStock must be nonnegative and LeadTimeWeeks must be positive.")
    if uploaded["StockCode"].duplicated().any():
        raise HTTPException(status_code=400, detail="StockCode must be unique in the stock CSV.")

    stock_data = uploaded
    return {"message": "Stock uploaded", "products": len(stock_data)}


def require_sales() -> pd.DataFrame:
    if sales_data is None:
        raise HTTPException(status_code=400, detail="Upload a sales CSV first using POST /upload.")
    return sales_data


def product_totals(data: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        data.groupby("StockCode", as_index=False)
        .agg(Quantity=("Quantity", "sum"), Description=("Description", "first"))
    )
    return grouped[["StockCode", "Description", "Quantity"]]


@app.get("/top-products")
def top_products():
    totals = product_totals(require_sales())
    return totals.sort_values(["Quantity", "StockCode"], ascending=[False, True]).head(10).to_dict("records")


@app.get("/slow-products")
def slow_products():
    totals = product_totals(require_sales())
    return totals.sort_values(["Quantity", "StockCode"], ascending=[True, True]).head(10).to_dict("records")


@app.get("/bought-together")
def bought_together():
    if not RULES_PATH.exists():
        raise HTTPException(status_code=404, detail="Rules have not been mined yet. Run python mine_rules.py.")
    rules = pd.read_csv(RULES_PATH, dtype={
        "antecedent_products": "string",
        "antecedent_names": "string",
        "consequent_products": "string",
        "consequent_names": "string",
    })
    if rules.empty:
        return []
    ranked = rules.sort_values(["lift", "confidence"], ascending=[False, False], kind="stable")
    selected = []
    used_products = set()
    for row in ranked.to_dict("records"):
        products = {
            product.strip()
            for field in ("antecedent_products", "consequent_products")
            for product in str(row[field]).split("|")
            if product.strip()
        }
        if products & used_products:
            continue
        selected.append(row)
        used_products.update(products)
        if len(selected) == 10:
            break
    return selected


@app.get("/monthly-trend")
def monthly_trend():
    data = require_sales().copy()
    data["Month"] = data["InvoiceDate"].dt.to_period("M").astype(str)
    monthly = (
        data.groupby("Month", as_index=False)
        .agg(Quantity=("Quantity", "sum"), Revenue=("Revenue", "sum"))
        .sort_values("Month")
    )
    return monthly.to_dict("records")


def complete_weekly_sales(data: pd.DataFrame) -> pd.DataFrame:
    """Weekly quantities with Monday starts and incomplete dataset edge weeks removed."""
    dated = data[["StockCode", "Quantity", "InvoiceDate"]].copy()
    dated["WeekStart"] = dated["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
    first_date = pd.Timestamp(dated["InvoiceDate"].min())
    last_date = pd.Timestamp(dated["InvoiceDate"].max())
    first_week = pd.Timestamp(dated["WeekStart"].min())
    last_week = pd.Timestamp(dated["WeekStart"].max())
    start = first_week + (pd.Timedelta(days=7) if first_date.normalize() > first_week else pd.Timedelta(days=0))
    end = last_week - (
        pd.Timedelta(days=7)
        if last_date.normalize() < (last_week + pd.Timedelta(days=6)).normalize()
        else pd.Timedelta(days=0)
    )
    totals = dated.groupby(["StockCode", "WeekStart"], as_index=False)["Quantity"].sum()
    totals = totals.loc[totals["WeekStart"].between(start, end)]
    weeks = pd.date_range(start, end, freq="W-MON")

    # Preserve each product's observed start, then fill all later weeks with zero.
    starts = totals.groupby("StockCode")["WeekStart"].min()
    grids = [
        pd.DataFrame({"StockCode": code, "WeekStart": weeks[weeks >= first_sale]})
        for code, first_sale in starts.items()
    ]
    if not grids:
        return pd.DataFrame(columns=["StockCode", "WeekStart", "Quantity"])
    grid = pd.concat(grids, ignore_index=True)
    return (
        grid.merge(totals, on=["StockCode", "WeekStart"], how="left")
        .fillna({"Quantity": 0})
        .sort_values(["StockCode", "WeekStart"], kind="stable")
    )


@app.get("/reorder")
def reorder_suggestions():
    sales = require_sales()
    if stock_data is None:
        raise HTTPException(status_code=400, detail="Upload stock first using POST /upload-stock.")

    weekly = complete_weekly_sales(sales)
    results = []
    for row in stock_data.itertuples(index=False):
        product = weekly.loc[weekly["StockCode"] == row.StockCode, "Quantity"]
        if product.empty:
            forecast = 0.0
            deviation = 0.0
        else:
            last_12 = product.tail(12)
            forecast = float(last_12.tail(4).mean())
            deviation = float(last_12.std(ddof=1)) if len(last_12) > 1 else 0.0

        lead_time = float(row.LeadTimeWeeks)
        safety_stock = 1.65 * deviation * sqrt(lead_time)
        reorder_point = forecast * lead_time + safety_stock
        if row.CurrentStock <= reorder_point:
            status = "Reorder"
            suggested_qty = max(0, ceil(reorder_point + 4 * forecast - row.CurrentStock))
        elif row.CurrentStock > reorder_point + 8 * forecast:
            status = "Overstocked"
            suggested_qty = 0
        else:
            status = "OK"
            suggested_qty = 0

        results.append({
            "StockCode": row.StockCode,
            "CurrentStock": row.CurrentStock,
            "LeadTimeWeeks": lead_time,
            "Forecast": round(forecast, 2),
            "SafetyStock": round(safety_stock, 2),
            "ReorderPoint": round(reorder_point, 2),
            "Status": status,
            "SuggestedQty": suggested_qty,
        })
    return results
