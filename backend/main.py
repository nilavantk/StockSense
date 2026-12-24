from io import BytesIO

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile


REQUIRED_COLUMNS = {
    "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
    "Price", "Customer ID", "Country", "Revenue",
}
sales_data: pd.DataFrame | None = None

app = FastAPI(title="StockSense API", version="1.0.0")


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
