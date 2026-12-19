"""Builds data/orders.csv from the raw Olist files (put unzipped CSVs in raw/).

Produces an enriched item-level dataset of delivered orders with revenue, freight,
customer unique ID, translated category, Brazilian macro-region, delivery lead time,
SLA delay vs. estimated delivery date, and customer review score.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "raw"
OUT_DIR = ROOT / "data"

STATE_TO_REGION = {
    "SP": "Southeast", "RJ": "Southeast", "MG": "Southeast", "ES": "Southeast",
    "PR": "South", "SC": "South", "RS": "South",
    "DF": "Midwest", "GO": "Midwest", "MT": "Midwest", "MS": "Midwest",
    "BA": "Northeast", "PE": "Northeast", "CE": "Northeast", "MA": "Northeast",
    "PB": "Northeast", "RN": "Northeast", "AL": "Northeast", "SE": "Northeast", "PI": "Northeast",
    "PA": "North", "AM": "North", "RO": "North", "TO": "North",
    "AC": "North", "AP": "North", "RR": "North",
}


def main() -> None:
    orders = pd.read_csv(
        RAW / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    orders = orders[orders["order_status"] == "delivered"].copy()

    customers = pd.read_csv(RAW / "olist_customers_dataset.csv")[
        ["customer_id", "customer_unique_id", "customer_state"]
    ]
    items = pd.read_csv(RAW / "olist_order_items_dataset.csv")[
        ["order_id", "order_item_id", "product_id", "price", "freight_value"]
    ]
    products = pd.read_csv(RAW / "olist_products_dataset.csv")[
        ["product_id", "product_category_name"]
    ]
    translations = pd.read_csv(RAW / "product_category_name_translation.csv")
    reviews = (
        pd.read_csv(RAW / "olist_order_reviews_dataset.csv")
        .groupby("order_id", as_index=False)["review_score"]
        .mean()
    )

    df = (
        items.merge(
            orders[
                [
                    "order_id",
                    "customer_id",
                    "order_purchase_timestamp",
                    "order_delivered_customer_date",
                    "order_estimated_delivery_date",
                ]
            ],
            on="order_id",
        )
        .merge(customers, on="customer_id")
        .merge(products, on="product_id", how="left")
        .merge(translations, on="product_category_name", how="left")
        .merge(reviews, on="order_id", how="left")
    )

    lead_days = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    delay_days = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0

    out = pd.DataFrame(
        {
            "order_id": df["order_id"],
            "order_date": df["order_purchase_timestamp"].dt.strftime("%Y-%m-%d"),
            "customer_id": df["customer_unique_id"],
            "category": df["product_category_name_english"].fillna("unclassified"),
            "price": df["price"].round(2),
            "freight_value": df["freight_value"].round(2),
            "quantity": 1,
            "state": df["customer_state"],
            "region": df["customer_state"].map(STATE_TO_REGION).fillna("Other"),
            "delivery_days": lead_days.round(2),
            "delay_days": delay_days.round(2),
            "review_score": df["review_score"].round(2),
        }
    )

    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "orders.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved {out_path} -> {len(out):,} rows, {out['order_id'].nunique():,} delivered orders.")


if __name__ == "__main__":
    main()
