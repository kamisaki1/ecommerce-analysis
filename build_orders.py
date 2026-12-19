"""Builds data/orders.csv from the raw Olist files (put the unzipped CSVs in raw/)."""
from pathlib import Path
import pandas as pd

R = Path(__file__).parent / "raw"
o = pd.read_csv(R / "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp"])
o = o[o["order_status"] == "delivered"]
c = pd.read_csv(R / "olist_customers_dataset.csv")[["customer_id", "customer_unique_id", "customer_state"]]
i = pd.read_csv(R / "olist_order_items_dataset.csv")
p = pd.read_csv(R / "olist_products_dataset.csv")[["product_id", "product_category_name"]]
t = pd.read_csv(R / "product_category_name_translation.csv")

df = (i.merge(o[["order_id", "customer_id", "order_purchase_timestamp"]], on="order_id")
        .merge(c, on="customer_id").merge(p, on="product_id", how="left")
        .merge(t, on="product_category_name", how="left"))
df["category"] = df["product_category_name_english"].fillna("unknown")
out = pd.DataFrame({
    "order_id": df["order_id"], "order_date": df["order_purchase_timestamp"].dt.date,
    "customer_id": df["customer_unique_id"], "category": df["category"],
    "price": df["price"], "quantity": 1, "region": df["customer_state"]})
(Path(__file__).parent / "data").mkdir(exist_ok=True)
out.to_csv(Path(__file__).parent / "data" / "orders.csv", index=False)
print(out.shape)
