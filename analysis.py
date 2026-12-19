"""E-commerce sales analysis | Análise de vendas de e-commerce.

Uses a real dataset if present at data/orders.csv with columns:
order_id, order_date, customer_id, category, price, quantity, region
(e.g. adapt Olist / Kaggle "Brazilian E-Commerce"). Otherwise generates
SAMPLE data so the pipeline runs end to end. Replace with real data before posting!
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "orders.csv"
OUT = ROOT / "images"
OUT.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def sample_data(n=20000, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    cats = ["Electronics", "Home", "Fashion", "Beauty", "Sports", "Books"]
    base = dict(zip(cats, [350, 120, 90, 60, 150, 40]))
    category = rng.choice(cats, n, p=[.2, .22, .2, .15, .13, .1])
    price = np.array([base[c] for c in category]) * rng.lognormal(0, .35, n)
    boost = 1 + 0.4 * (dates.month == 11)  # Black Friday effect
    return pd.DataFrame({
        "order_id": np.arange(n),
        "order_date": dates,
        "customer_id": rng.integers(0, 7000, n),
        "category": category,
        "price": (price * boost).round(2),
        "quantity": rng.integers(1, 4, n),
        "region": rng.choice(["Southeast", "South", "Northeast", "Midwest", "North"], n, p=[.45, .2, .2, .1, .05]),
    })


df = pd.read_csv(DATA, parse_dates=["order_date"]) if DATA.exists() else sample_data()
df["revenue"] = df["price"] * df["quantity"]
df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()

# 1) Monthly revenue
m = df.groupby("month")["revenue"].sum()
ax = m.plot(figsize=(10, 4), marker="o", title="Monthly revenue")
ax.set_ylabel("Revenue"); plt.tight_layout(); plt.savefig(OUT / "1_monthly_revenue.png", dpi=150); plt.close()

# 2) Revenue by category
c = df.groupby("category")["revenue"].sum().sort_values()
c.tail(10).plot.barh(figsize=(9, 5), title="Top 10 categories by revenue")
plt.tight_layout(); plt.savefig(OUT / "2_category.png", dpi=150); plt.close()

# 3) RFM-lite customer segmentation
snap = df["order_date"].max() + pd.Timedelta(days=1)
rfm = df.groupby("customer_id").agg(recency=("order_date", lambda s: (snap - s.max()).days),
                                   frequency=("order_id", "nunique"),
                                   monetary=("revenue", "sum"))
rfm["segment"] = pd.qcut(rfm["monetary"].rank(method="first"), 4, labels=["Low", "Mid", "High", "VIP"])
share = rfm.groupby("segment", observed=True)["monetary"].sum() / rfm["monetary"].sum()
share.plot.bar(figsize=(6, 4), title="Revenue share by customer segment (quartiles)")
plt.ylabel("Share"); plt.tight_layout(); plt.savefig(OUT / "3_segments.png", dpi=150); plt.close()

# 4) Repeat-customer rate
repeat = (rfm["frequency"] > 1).mean()

print(f"Total revenue: {df['revenue'].sum():,.0f}")
print(f"Orders: {df['order_id'].nunique():,} | Customers: {df['customer_id'].nunique():,}")
print(f"Top category: {c.idxmax()} ({c.max() / c.sum():.0%} of revenue)")
print(f"Best month: {m.idxmax():%Y-%m}")
print(f"Top 25% customers = {share['VIP']:.0%} of revenue")
print(f"Repeat customer rate: {repeat:.0%}")
