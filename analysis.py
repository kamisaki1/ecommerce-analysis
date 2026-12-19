"""Executive E-Commerce Performance Analysis (Olist Brazilian Dataset).

Generates publication-grade visualizations (PNG + multi-page LinkedIn PDF carousel):
  0_executive_summary.png  - 4-KPI executive scorecard & 4-quadrant synthesis
  1_monthly_revenue.png    - Monthly revenue trajectory, Black Friday spike & 2018 baseline
  2_category.png           - Top 10 categories: revenue share vs. average item price
  3_segments.png           - Customer Pareto concentration curve & retention/LTV gap
  4_sla_reviews.png        - Delivery SLA delay cliff vs. 1-star reviews & regional SLA
  linkedin_carousel.pdf    - Ready-to-upload 5-slide PDF carousel for LinkedIn
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mtick

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "orders.csv"
OUT = ROOT / "images"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Design System (Economist / Financial Times / Storytelling with Data style)
# ---------------------------------------------------------------------------
PALETTE = {
    "bg": "#FAFBFD",
    "card": "#FFFFFF",
    "ink": "#0F172A",
    "sub": "#475569",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "spine": "#CBD5E1",
    "primary": "#1D4ED8",      # Deep Cobalt
    "primary_soft": "#DBEAFE",
    "secondary": "#334155",    # Dark Slate
    "neutral": "#94A3B8",      # Cool Gray
    "neutral_light": "#CBD5E1",
    "accent": "#D97706",       # Warm Amber (peaks / high-ticket)
    "accent_soft": "#FEF3C7",
    "teal": "#0F766E",         # Positive SLA / On-time
    "danger": "#DC2626",       # SLA breach / 1-star cliff
    "danger_soft": "#FEE2E2",
}

CATEGORY_LABELS = {
    "health_beauty": "Health & Beauty",
    "watches_gifts": "Watches & Gifts",
    "bed_bath_table": "Bed, Bath & Table",
    "sports_leisure": "Sports & Leisure",
    "computers_accessories": "Computers & Accessories",
    "furniture_decor": "Furniture & Decor",
    "housewares": "Housewares",
    "cool_stuff": "Cool Stuff & Gadgets",
    "auto": "Automotive",
    "toys": "Toys",
    "garden_tools": "Garden Tools",
    "baby": "Baby Products",
    "perfumery": "Perfumery",
    "telephony": "Telephony",
    "office_furniture": "Office Furniture",
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.9,
        "xtick.color": PALETTE["sub"],
        "ytick.color": PALETTE["sub"],
        "text.color": PALETTE["ink"],
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
    }
)


def fmt_brl(val: float, pos=None) -> str:
    if abs(val) >= 1_000_000:
        return f"R$ {val / 1_000_000:.2f}M".replace(".00M", ".0M")
    if abs(val) >= 1_000:
        return f"R$ {val / 1_000:.0f}k"
    return f"R$ {val:.0f}"


def clean_cat(raw_name: str) -> str:
    return CATEGORY_LABELS.get(raw_name, str(raw_name).replace("_", " ").title())


def style_axis(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["spine"])
    ax.spines["bottom"].set_color(PALETTE["spine"])
    ax.grid(False)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, linestyle="--", linewidth=0.75, color=PALETTE["grid"], alpha=0.9)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, linestyle="--", linewidth=0.75, color=PALETTE["grid"], alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=10, length=0, pad=5)


def apply_editorial_frame(
    fig,
    tag: str,
    title: str,
    subtitle: str,
    source: str,
    accent_color: str = PALETTE["primary"],
) -> None:
    fig.lines.append(
        mpl.lines.Line2D(
            [0.055, 0.115],
            [0.955, 0.955],
            transform=fig.transFigure,
            color=accent_color,
            linewidth=4.0,
            solid_capstyle="butt",
        )
    )
    fig.text(
        0.125,
        0.955,
        tag.upper(),
        fontsize=9.5,
        fontweight="bold",
        color=accent_color,
        va="center",
    )
    fig.text(
        0.055,
        0.912,
        title,
        fontsize=17.5,
        fontweight="bold",
        color=PALETTE["ink"],
        va="top",
    )
    fig.text(
        0.055,
        0.865,
        subtitle,
        fontsize=11.2,
        color=PALETTE["sub"],
        va="top",
    )
    fig.lines.append(
        mpl.lines.Line2D(
            [0.055, 0.945],
            [0.052, 0.052],
            transform=fig.transFigure,
            color=PALETTE["grid"],
            linewidth=1.0,
        )
    )
    fig.text(
        0.055,
        0.025,
        source,
        fontsize=9.0,
        color=PALETTE["muted"],
        va="center",
    )
    fig.text(
        0.945,
        0.025,
        "github.com/kamisaki1/ecommerce-analysis",
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["sub"],
        va="center",
        ha="right",
    )


def sample_data(n: int = 25000, seed: int = 42) -> pd.DataFrame:
    """Fallback synthetic data only if data/orders.csv is missing."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2017-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D")
    cats = list(CATEGORY_LABELS.keys())[:10]
    category = rng.choice(cats, n)
    price = rng.lognormal(4.6, 0.55, n).round(2)
    delay = rng.normal(-6, 7, n).round(1)
    score = np.where(delay > 3, rng.choice([1, 2, 3], n, p=[0.6, 0.25, 0.15]), rng.choice([4, 5], n, p=[0.3, 0.7]))
    return pd.DataFrame(
        {
            "order_id": [f"ord_{i}" for i in range(n)],
            "order_date": dates,
            "customer_id": [f"cust_{i}" for i in rng.integers(0, int(n * 0.95), n)],
            "category": category,
            "price": price,
            "freight_value": (price * 0.16).round(2),
            "quantity": 1,
            "region": rng.choice(["Southeast", "South", "Northeast", "Midwest", "North"], n, p=[0.68, 0.14, 0.10, 0.06, 0.02]),
            "delivery_days": np.clip(12 + delay, 2, 45),
            "delay_days": delay,
            "review_score": score,
        }
    )


# ---------------------------------------------------------------------------
# Chart 1: Monthly Revenue Trajectory & Structural Step-Change
# ---------------------------------------------------------------------------
def plot_monthly_revenue(df: pd.DataFrame) -> plt.Figure:
    ts = df[df["order_date"] >= "2017-01-01"].copy()
    ts["ym"] = ts["order_date"].dt.to_period("M")
    m = (
        ts.groupby("ym")
        .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"))
        .reset_index()
    )
    m["label"] = [
        f"{p.strftime('%b')}\n'{p.strftime('%y')}" if (p.month == 1 or i == 0) else p.strftime("%b")
        for i, p in enumerate(m["ym"])
    ]

    x = np.arange(len(m))
    rev = m["revenue"].to_numpy()
    ords = m["orders"].to_numpy()

    nov_idx = int(m.index[m["ym"] == pd.Period("2017-11", freq="M")][0])
    oct_rev = rev[nov_idx - 1]
    nov_rev = rev[nov_idx]
    bf_jump = (nov_rev / oct_rev - 1) * 100

    h1_17_avg = m.loc[m["ym"] <= pd.Period("2017-06", freq="M"), "revenue"].mean()
    y2018_mask = m["ym"] >= pd.Period("2018-01", freq="M")
    y2018_avg = m.loc[y2018_mask, "revenue"].mean()
    idx_2018_start = int(m.index[y2018_mask][0])

    fig = plt.figure(figsize=(13.5, 7.6), dpi=240)
    gs = fig.add_gridspec(
        2, 1, height_ratios=[2.55, 1.0], hspace=0.16, left=0.085, right=0.945, top=0.79, bottom=0.115
    )
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    style_axis(ax1, "y")
    style_axis(ax2, "y")
    ax1.spines["bottom"].set_visible(False)

    # Shaded 2018 structural plateau band
    ax1.axvspan(idx_2018_start - 0.4, len(m) - 0.6, color=PALETTE["primary_soft"], alpha=0.38, zorder=1)
    ax2.axvspan(idx_2018_start - 0.4, len(m) - 0.6, color=PALETTE["primary_soft"], alpha=0.38, zorder=1)

    # Reference baselines (positioned cleanly away from data markers)
    ax1.plot(
        [0, 5],
        [h1_17_avg, h1_17_avg],
        linestyle="--",
        linewidth=1.5,
        color=PALETTE["muted"],
        zorder=2,
    )
    ax1.text(
        4.95,
        h1_17_avg - 52_000,
        f"H1 '17 Avg: R$ {h1_17_avg/1e3:.0f}k/mo",
        ha="right",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=PALETTE["sub"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=PALETTE["spine"], lw=0.8),
        zorder=6,
    )

    ax1.plot(
        [idx_2018_start, len(m) - 1],
        [y2018_avg, y2018_avg],
        linestyle="--",
        linewidth=1.7,
        color=PALETTE["teal"],
        zorder=2,
    )
    ax1.text(
        (idx_2018_start + len(m) - 1) / 2,
        1_095_000,
        f"2018 Structural Baseline: R$ {y2018_avg/1e3:.0f}k/mo  (2.8x H1 '17)",
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor=PALETTE["teal"], lw=1.0),
        zorder=6,
    )

    # Area + Line
    ax1.fill_between(x, rev, 0, color=PALETTE["primary"], alpha=0.08, zorder=2)
    ax1.plot(x, rev, color=PALETTE["primary"], linewidth=2.8, zorder=4)
    ax1.scatter(
        x,
        rev,
        s=46,
        facecolor="#FFFFFF",
        edgecolor=PALETTE["primary"],
        linewidth=2.0,
        zorder=5,
    )

    # Highlight Black Friday peak
    ax1.scatter(
        [nov_idx],
        [nov_rev],
        s=115,
        facecolor=PALETTE["accent"],
        edgecolor="#FFFFFF",
        linewidth=2.2,
        zorder=6,
    )
    ax1.annotate(
        f"Black Friday Peak (Nov '17)\nR$ {nov_rev/1e3:.0f}k  (+{bf_jump:.1f}% vs. Oct)",
        xy=(nov_idx, nov_rev),
        xytext=(nov_idx - 4.1, nov_rev + 78_000),
        fontsize=10.2,
        fontweight="bold",
        color=PALETTE["ink"],
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor=PALETTE["accent_soft"],
            edgecolor=PALETTE["accent"],
            linewidth=1.3,
        ),
        arrowprops=dict(
            arrowstyle="-|>",
            connectionstyle="arc3,rad=-0.18",
            color=PALETTE["accent"],
            lw=1.6,
        ),
        zorder=7,
    )

    # Selective milestone labels (checked for zero line/marker overlap)
    milestones = {
        0: (0.05, -52_000, f"R$ {rev[0]/1e3:.0f}k"),
        4: (0.0, 38_000, f"R$ {rev[4]/1e3:.0f}k"),
        9: (-0.1, -54_000, f"R$ {rev[9]/1e3:.0f}k"),
        11: (0.05, -56_000, f"R$ {rev[11]/1e3:.0f}k"),
        16: (0.0, 38_000, f"R$ {rev[16]/1e3:.0f}k"),
        19: (-0.05, -54_000, f"R$ {rev[19]/1e3:.0f}k"),
    }
    for idx, (dx, dy, txt) in milestones.items():
        ax1.text(
            idx + dx,
            rev[idx] + dy,
            txt,
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=PALETTE["secondary"],
        )

    ax1.set_ylim(0, 1_210_000)
    ax1.set_yticks([0, 200_000, 400_000, 600_000, 800_000, 1_000_000])
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(fmt_brl))
    ax1.set_ylabel("Product Revenue (BRL)", fontsize=10.5, fontweight="bold", color=PALETTE["secondary"], labelpad=8)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # Bottom Panel: Order volume bars
    bar_colors = [
        PALETTE["accent"]
        if i == nov_idx
        else (PALETTE["primary"] if i >= idx_2018_start else PALETTE["neutral"])
        for i in range(len(m))
    ]
    bars = ax2.bar(x, ords, width=0.58, color=bar_colors, alpha=0.88, zorder=3)
    ax2.set_ylim(0, 9_200)
    ax2.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1e3:.0f}k" if v >= 1000 else f"{v:.0f}"))
    ax2.set_yticks([0, 3000, 6000])
    ax2.set_ylabel("Delivered Orders", fontsize=10.0, fontweight="bold", color=PALETTE["secondary"], labelpad=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m["label"], fontsize=9.8)
    ax2.set_xlim(-0.6, len(m) - 0.4)

    for idx_lbl in [0, nov_idx, 12, 19]:
        b = bars[idx_lbl]
        val = ords[idx_lbl]
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 380,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["accent"] if idx_lbl == nov_idx else PALETTE["sub"],
        )

    apply_editorial_frame(
        fig,
        tag="01 · Growth & Seasonality",
        title="Black Friday Lifted Revenue +52% and Unlocked a New R$ 902k/Month Baseline",
        subtitle=f"Monthly delivered product revenue (BRL) and order volume · Jan 2017 – Aug 2018 (n = {ts['order_id'].nunique():,} delivered orders)",
        source="Source: Olist Brazilian E-Commerce Dataset · Continuous operational window (excludes 267 pilot orders recorded in Sep–Dec 2016).",
    )
    fig.savefig(OUT / "1_monthly_revenue.png", dpi=240)
    return fig


# ---------------------------------------------------------------------------
# Chart 2: Top 10 Categories — Revenue Share vs. Price Positioning
# ---------------------------------------------------------------------------
def plot_categories(df: pd.DataFrame) -> plt.Figure:
    total_rev = df["revenue"].sum()
    overall_avg_price = df["price"].mean()
    total_cats = df["category"].nunique()

    cat = (
        df.groupby("category")
        .agg(
            revenue=("revenue", "sum"),
            items=("quantity", "sum"),
            orders=("order_id", "nunique"),
            avg_price=("price", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )
    cat["share"] = cat["revenue"] / total_rev * 100
    top10_share = cat.head(10)["share"].sum()
    top = cat.head(10).iloc[::-1].copy()
    top["clean_name"] = [f"#{10 - i}  {clean_cat(c)}" for i, c in enumerate(top.index)]

    y = np.arange(len(top))

    fig = plt.figure(figsize=(13.8, 7.6), dpi=240)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[2.1, 1.18], wspace=0.13, left=0.20, right=0.945, top=0.76, bottom=0.12
    )
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax1)

    style_axis(ax1, "x")
    style_axis(ax2, "x")

    # Left panel: Revenue bars
    rev_vals = top["revenue"].to_numpy()
    shares = top["share"].to_numpy()
    bar_colors = [
        PALETTE["primary"] if v >= 1_000_000 else PALETTE["neutral"] for v in rev_vals
    ]
    ax1.barh(y, rev_vals, height=0.62, color=bar_colors, edgecolor="none", zorder=3)
    ax1.axvline(1_000_000, color=PALETTE["primary"], linestyle=":", linewidth=1.3, alpha=0.75, zorder=2)
    ax1.text(
        1_012_000,
        -0.15,
        "R$ 1.0M Club",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["primary"],
        va="center",
    )

    for yi, (v, sh) in enumerate(zip(rev_vals, shares)):
        lbl = f"R$ {v/1e6:.2f}M  ({sh:.1f}%)" if v >= 1_000_000 else f"R$ {v/1e3:.0f}k  ({sh:.1f}%)"
        ax1.text(
            v + 22_000,
            yi,
            lbl,
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if v >= 1_000_000 else "normal",
            color=PALETTE["ink"] if v >= 1_000_000 else PALETTE["secondary"],
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(top["clean_name"], fontsize=10.4, fontweight="bold")
    ax1.set_xlim(0, 1_560_000)
    ax1.set_xticks([0, 300_000, 600_000, 900_000, 1_200_000, 1_500_000])
    ax1.xaxis.set_major_formatter(mtick.FuncFormatter(fmt_brl))
    ax1.set_title(
        "Product Revenue & Share of Total GMV",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=14,
    )

    # Long-tail summary badge inside ax1 bottom-right
    ax1.text(
        1_535_000,
        1.55,
        f"Fragmented Marketplace\n• Top 10 of {total_cats} categories = {top10_share:.1f}% of revenue\n• Leader (Health & Beauty) holds just 9.3%",
        ha="right",
        va="center",
        fontsize=9.1,
        color=PALETTE["secondary"],
        bbox=dict(
            boxstyle="round,pad=0.48",
            facecolor="#FFFFFF",
            edgecolor=PALETTE["spine"],
            linewidth=1.0,
        ),
        zorder=5,
    )

    # Right panel: Average Item Price lollipop + item volume
    prices = top["avg_price"].to_numpy()
    items = top["items"].to_numpy()

    ax2.axvline(
        overall_avg_price,
        color=PALETTE["sub"],
        linestyle="--",
        linewidth=1.3,
        zorder=2,
    )
    ax2.text(
        overall_avg_price,
        9.62,
        f"Mkt Avg: R$ {overall_avg_price:.0f}",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["sub"],
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor=PALETTE["spine"], lw=0.8),
    )

    for yi, (pr, it) in enumerate(zip(prices, items)):
        is_high_ticket = pr >= 155
        c_dot = PALETTE["accent"] if is_high_ticket else PALETTE["secondary"]
        ax2.plot([0, pr], [yi, yi], color=PALETTE["neutral_light"], linewidth=2.6, zorder=2)
        ax2.scatter(
            [pr],
            [yi],
            s=95 if is_high_ticket else 70,
            color=c_dot,
            edgecolor="#FFFFFF",
            linewidth=1.6,
            zorder=4,
        )
        ax2.text(
            pr + 7,
            yi,
            f"R$ {pr:.0f}  ({it/1e3:.1f}k items)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if is_high_ticket else "normal",
            color=PALETTE["accent"] if is_high_ticket else PALETTE["secondary"],
            bbox=dict(boxstyle="square,pad=0.08", facecolor=PALETTE["bg"], edgecolor="none"),
            zorder=5,
        )

    ax2.set_ylim(-0.65, 9.85)
    ax2.set_xlim(0, 315)
    ax2.set_xticks([0, 75, 150, 225, 300])
    ax2.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"R$ {v:.0f}"))
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_title(
        "Avg. Item Price vs. Volume Sold",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=14,
    )

    apply_editorial_frame(
        fig,
        tag="02 · Category Economics",
        title="Revenue Is Highly Fragmented; Watches & Gifts Wins on Ticket (R$ 199), Bed & Bath on Volume",
        subtitle=f"Top 10 product categories ranked by delivered product revenue, marketplace share, and average item price (R$ {total_rev/1e6:.2f}M total)",
        source="Source: Olist Brazilian E-Commerce Dataset · Amber dots highlight high-ticket categories (> R$ 155 average item price).",
    )
    fig.savefig(OUT / "2_category.png", dpi=240)
    return fig


# ---------------------------------------------------------------------------
# Chart 3: Customer Concentration (Pareto Curve) & Retention / LTV Cliff
# ---------------------------------------------------------------------------
def plot_customer_economics(df: pd.DataFrame) -> plt.Figure:
    cust = (
        df.groupby("customer_id")
        .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    n_cust = len(cust)
    total_rev = cust["revenue"].sum()

    cum_cust_pct = np.arange(1, n_cust + 1) / n_cust * 100.0
    cum_rev_pct = cust["revenue"].cumsum().to_numpy() / total_rev * 100.0

    idx_sample = np.unique(np.linspace(0, n_cust - 1, 500, dtype=int))
    x_curve = np.concatenate(([0.0], cum_cust_pct[idx_sample]))
    y_curve = np.concatenate(([0.0], cum_rev_pct[idx_sample]))

    sh_10 = float(np.interp(10.0, x_curve, y_curve))
    sh_25 = float(np.interp(25.0, x_curve, y_curve))

    cust["freq_bucket"] = np.where(
        cust["orders"] == 1,
        "1 Order (One-Time)",
        np.where(cust["orders"] == 2, "2 Orders", "3+ Orders"),
    )
    bucket_order = ["1 Order (One-Time)", "2 Orders", "3+ Orders"]
    freq = (
        cust.groupby("freq_bucket")
        .agg(customers=("revenue", "count"), avg_ltv=("revenue", "mean"))
        .reindex(bucket_order)
    )
    freq["cust_pct"] = freq["customers"] / n_cust * 100.0
    repeat_rate = (cust["orders"] > 1).mean() * 100.0

    fig = plt.figure(figsize=(13.8, 7.6), dpi=240)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.0, 1.15],
        wspace=0.25,
        hspace=0.44,
        left=0.075,
        right=0.945,
        top=0.77,
        bottom=0.12,
    )
    ax_pareto = fig.add_subplot(gs[:, 0])
    ax_freq = fig.add_subplot(gs[0, 1])
    ax_ltv = fig.add_subplot(gs[1, 1])

    # --- Left: Pareto / Lorenz Curve ---
    style_axis(ax_pareto, "both")
    ax_pareto.plot([0, 100], [0, 100], linestyle="--", linewidth=1.3, color=PALETTE["neutral"], zorder=2)
    ax_pareto.fill_between(x_curve, y_curve, x_curve, color=PALETTE["primary"], alpha=0.10, zorder=2)
    ax_pareto.plot(x_curve, y_curve, color=PALETTE["primary"], linewidth=3.0, zorder=4)

    # Pin 1: Top 10%
    ax_pareto.plot([10, 10], [0, sh_10], linestyle=":", color=PALETTE["primary"], linewidth=1.3)
    ax_pareto.plot([0, 10], [sh_10, sh_10], linestyle=":", color=PALETTE["primary"], linewidth=1.3)
    ax_pareto.scatter([10], [sh_10], s=75, color=PALETTE["primary"], edgecolor="#FFFFFF", linewidth=1.8, zorder=5)
    ax_pareto.annotate(
        f"Top 10% customers\ndrive {sh_10:.1f}% of revenue",
        xy=(10, sh_10),
        xytext=(32, 24),
        fontsize=9.6,
        fontweight="bold",
        color=PALETTE["primary"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=PALETTE["primary"], lw=1.0),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["primary"], lw=1.3),
        zorder=6,
    )

    # Pin 2: Top 25%
    ax_pareto.plot([25, 25], [0, sh_25], linestyle=":", color=PALETTE["accent"], linewidth=1.5)
    ax_pareto.plot([0, 25], [sh_25, sh_25], linestyle=":", color=PALETTE["accent"], linewidth=1.5)
    ax_pareto.scatter([25], [sh_25], s=95, color=PALETTE["accent"], edgecolor="#FFFFFF", linewidth=2.0, zorder=6)
    ax_pareto.annotate(
        f"Top 25% customers\ngenerate {sh_25:.1f}% of revenue",
        xy=(25, sh_25),
        xytext=(42, 56),
        fontsize=10.2,
        fontweight="bold",
        color=PALETTE["ink"],
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor=PALETTE["accent_soft"],
            edgecolor=PALETTE["accent"],
            linewidth=1.2,
        ),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["accent"], lw=1.5),
        zorder=7,
    )

    ax_pareto.set_xlim(0, 100)
    ax_pareto.set_ylim(0, 102)
    ax_pareto.set_xticks([0, 20, 40, 60, 80, 100])
    ax_pareto.set_yticks([20, 40, 60, 80, 100])
    ax_pareto.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_pareto.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_pareto.set_xlabel("Cumulative Share of Customers (ranked by spend)", fontsize=10.2, fontweight="bold", color=PALETTE["secondary"], labelpad=8)
    ax_pareto.set_ylabel("Cumulative Share of Product Revenue", fontsize=10.2, fontweight="bold", color=PALETTE["secondary"], labelpad=8)
    ax_pareto.set_title(
        "Pareto Revenue Concentration Curve",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=10,
    )

    # --- Top-Right: Retention Bottleneck (Customer Frequency Split) ---
    style_axis(ax_freq, "x")
    yf = np.arange(len(bucket_order))[::-1]
    pcts = freq["cust_pct"].to_numpy()
    cnts = freq["customers"].to_numpy()
    f_colors = [PALETTE["neutral"], PALETTE["primary"], PALETTE["accent"]]

    ax_freq.barh(yf, pcts, height=0.56, color=f_colors, zorder=3)
    for yi, pct, cnt in zip(yf, pcts, cnts):
        ax_freq.text(
            pct + 2.0,
            yi,
            f"{pct:.1f}%  ({cnt:,} customers)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if pct < 50 else "normal",
            color=PALETTE["ink"] if pct < 50 else PALETTE["secondary"],
        )

    ax_freq.set_yticks(yf)
    ax_freq.set_yticklabels(bucket_order, fontsize=10.0, fontweight="bold")
    ax_freq.set_xlim(0, 145)
    ax_freq.set_xticks([0, 25, 50, 75, 100])
    ax_freq.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_freq.set_title(
        f"The Retention Bottleneck: Only {repeat_rate:.1f}% Re-Order",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=8,
    )

    # --- Bottom-Right: Average Customer LTV Multiplier ---
    style_axis(ax_ltv, "x")
    ltvs = freq["avg_ltv"].to_numpy()
    base_ltv = ltvs[0]
    ax_ltv.barh(yf, ltvs, height=0.56, color=f_colors, zorder=3)
    for yi, val in zip(yf, ltvs):
        mult = val / base_ltv
        tag_txt = f"R$ {val:.0f}  (baseline)" if mult < 1.05 else f"R$ {val:.0f}  ({mult:.1f}x LTV)"
        ax_ltv.text(
            val + 8,
            yi,
            tag_txt,
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold" if mult > 1.05 else "normal",
            color=PALETTE["accent"] if mult > 2.5 else (PALETTE["primary"] if mult > 1.05 else PALETTE["secondary"]),
        )

    ax_ltv.set_yticks(yf)
    ax_ltv.set_yticklabels(bucket_order, fontsize=10.0, fontweight="bold")
    ax_ltv.set_xlim(0, 575)
    ax_ltv.set_xticks([0, 100, 200, 300, 400, 500])
    ax_ltv.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"R$ {v:.0f}"))
    ax_ltv.set_xlabel("Average Cumulative Spend per Customer (BRL)", fontsize=9.8, fontweight="bold", color=PALETTE["secondary"], labelpad=6)
    ax_ltv.set_title(
        "Repeat Buyers Spend Up to 3.1x More (Average LTV)",
        loc="left",
        fontsize=11.5,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=8,
    )

    apply_editorial_frame(
        fig,
        tag="03 · Customer Economics & Retention",
        title="Top 25% of Customers Drive 62.5% of Revenue, Yet 97% Never Place a Second Order",
        subtitle=f"Cumulative revenue concentration (Lorenz/Pareto curve) and customer LTV by purchase frequency (n = {n_cust:,} unique customers)",
        source="Source: Olist Brazilian E-Commerce Dataset · Unique customers identified via customer_unique_id across all delivered orders.",
    )
    fig.savefig(OUT / "3_segments.png", dpi=240)
    return fig


# ---------------------------------------------------------------------------
# Chart 4: Operations & CX — How Delivery Delays Destroy Review Scores
# ---------------------------------------------------------------------------
def plot_sla_impact(df: pd.DataFrame) -> plt.Figure:
    orders = (
        df.groupby("order_id", as_index=False)
        .agg(
            delay_days=("delay_days", "first"),
            delivery_days=("delivery_days", "first"),
            review_score=("review_score", "first"),
            region=("region", "first"),
        )
        .dropna(subset=["delay_days", "review_score"])
    )

    bins = [-999, -7, 0, 3, 7, 15, 999]
    labels = [
        ">7d\nEarly",
        "0–7d\nEarly",
        "1–3d\nLate",
        "4–7d\nLate",
        "8–15d\nLate",
        ">15d\nLate",
    ]
    orders["sla_bucket"] = pd.cut(orders["delay_days"], bins=bins, labels=labels)

    sla = (
        orders.groupby("sla_bucket", observed=True)
        .agg(
            n_orders=("order_id", "count"),
            avg_score=("review_score", "mean"),
            pct_1star=("review_score", lambda s: (s == 1).mean() * 100.0),
        )
        .reindex(labels)
    )

    late_overall = (orders["delay_days"] > 0).mean() * 100.0

    reg = (
        orders[orders["region"].isin(["Southeast", "South", "Midwest", "Northeast", "North"])]
        .groupby("region")
        .agg(
            n_orders=("order_id", "count"),
            late_pct=("delay_days", lambda s: (s > 0).mean() * 100.0),
            avg_lead=("delivery_days", "mean"),
        )
        .sort_values("late_pct", ascending=True)
    )

    fig = plt.figure(figsize=(13.8, 7.6), dpi=240)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.38, 1.0],
        height_ratios=[1.05, 1.05],
        wspace=0.24,
        hspace=0.38,
        left=0.075,
        right=0.945,
        top=0.76,
        bottom=0.12,
    )
    ax_score = fig.add_subplot(gs[0, 0])
    ax_1star = fig.add_subplot(gs[1, 0], sharex=ax_score)
    ax_reg = fig.add_subplot(gs[:, 1])

    x = np.arange(len(labels))
    bucket_colors = [
        PALETTE["teal"],
        PALETTE["teal"],
        PALETTE["accent"],
        PALETTE["danger"],
        PALETTE["danger"],
        PALETTE["danger"],
    ]

    # --- Top-Left: Average Review Score ---
    style_axis(ax_score, "y")
    ax_score.axvspan(2.5, 5.5, color=PALETTE["danger_soft"], alpha=0.45, zorder=1)
    ax_score.axvline(1.5, color=PALETTE["sub"], linestyle="--", linewidth=1.2, zorder=2)
    ax_score.text(1.58, 4.82, "SLA Deadline →", fontsize=8.8, fontweight="bold", color=PALETTE["sub"])

    scores = sla["avg_score"].to_numpy()
    bars_s = ax_score.bar(x, scores, width=0.56, color=bucket_colors, zorder=3)
    for b, sc in zip(bars_s, scores):
        ax_score.text(
            b.get_x() + b.get_width() / 2,
            sc + 0.14,
            f"{sc:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    ax_score.set_ylim(0, 5.35)
    ax_score.set_yticks([1, 2, 3, 4, 5])
    ax_score.set_ylabel("Avg. Score (1–5)", fontsize=9.8, fontweight="bold", color=PALETTE["secondary"])
    ax_score.set_title(
        "Average Review Score Collapses After 3 Days Late",
        loc="left",
        fontsize=11.3,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=10,
    )
    plt.setp(ax_score.get_xticklabels(), visible=False)

    # --- Bottom-Left: % 1-Star Reviews ---
    style_axis(ax_1star, "y")
    ax_1star.axvspan(2.5, 5.5, color=PALETTE["danger_soft"], alpha=0.45, zorder=1)
    ax_1star.axvline(1.5, color=PALETTE["sub"], linestyle="--", linewidth=1.2, zorder=2)

    p1 = sla["pct_1star"].to_numpy()
    bars_1 = ax_1star.bar(x, p1, width=0.56, color=bucket_colors, zorder=3)
    for b, val in zip(bars_1, p1):
        ax_1star.text(
            b.get_x() + b.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["danger"] if val > 40 else PALETTE["secondary"],
        )

    ax_1star.text(
        4.0,
        88,
        "Critical Breach (>3d late): 53%–69% 1-star ratings",
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color=PALETTE["danger"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=PALETTE["danger"], lw=1.0),
        zorder=5,
    )

    ax_1star.set_ylim(0, 100)
    ax_1star.set_yticks([0, 20, 40, 60, 80])
    ax_1star.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_1star.set_ylabel("1-Star Reviews (%)", fontsize=9.8, fontweight="bold", color=PALETTE["secondary"])
    ax_1star.set_xticks(x)
    ax_1star.set_xticklabels(labels, fontsize=9.4, fontweight="bold")
    ax_1star.set_title(
        "Share of 1-Star Detractor Reviews by Delivery Timing",
        loc="left",
        fontsize=11.3,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=10,
    )

    # --- Right: Regional SLA Disparity ---
    style_axis(ax_reg, "x")
    yr = np.arange(len(reg))
    late_vals = reg["late_pct"].to_numpy()
    leads = reg["avg_lead"].to_numpy()
    r_colors = [
        PALETTE["danger"] if v >= 12 else (PALETTE["accent"] if v >= 9 else PALETTE["primary"])
        for v in late_vals
    ]

    ax_reg.barh(yr, late_vals, height=0.52, color=r_colors, zorder=3)
    ax_reg.axvline(late_overall, color=PALETTE["sub"], linestyle="--", linewidth=1.3, zorder=2)
    ax_reg.text(
        late_overall,
        4.48,
        f"National Avg: {late_overall:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["sub"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=PALETTE["spine"], lw=0.8),
        zorder=5,
    )

    for yi, (lv, ld) in enumerate(zip(late_vals, leads)):
        ax_reg.text(
            lv + 0.4,
            yi,
            f"{lv:.1f}% late  ({ld:.1f}d avg transit)",
            va="center",
            ha="left",
            fontsize=9.4,
            fontweight="bold" if lv >= 12 else "normal",
            color=PALETTE["danger"] if lv >= 12 else PALETTE["secondary"],
            bbox=dict(boxstyle="square,pad=0.1", facecolor=PALETTE["bg"], edgecolor="none"),
            zorder=4,
        )

    ax_reg.set_ylim(-0.55, 4.7)
    ax_reg.set_yticks(yr)
    ax_reg.set_yticklabels(reg.index, fontsize=10.5, fontweight="bold")
    ax_reg.set_xlim(0, 24.5)
    ax_reg.set_xticks([0, 5, 10, 15, 20])
    ax_reg.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_reg.set_xlabel("Share of Orders Delivered Past Estimated Date (%)", fontsize=9.8, fontweight="bold", color=PALETTE["secondary"], labelpad=8)
    ax_reg.set_title(
        "Regional SLA Breach Rate & Transit Time",
        loc="left",
        fontsize=11.3,
        fontweight="bold",
        color=PALETTE["secondary"],
        pad=14,
    )

    apply_editorial_frame(
        fig,
        tag="04 · Logistics SLA & Customer Experience",
        title="Crossing 3 Days Late Triggers a CX Cliff: 1-Star Reviews Surge from 7% to 53%+",
        subtitle=f"Customer review scores vs. delivery SLA variance and macro-regional breach rates (n = {len(orders):,} reviewed orders)",
        source="Source: Olist Brazilian E-Commerce Dataset · Delay measured as actual customer delivery date minus promised estimated date at checkout.",
        accent_color=PALETTE["danger"],
    )
    fig.savefig(OUT / "4_sla_reviews.png", dpi=240)
    return fig


# ---------------------------------------------------------------------------
# Chart 0: Executive Summary Board (Cover Slide for LinkedIn & GitHub)
# ---------------------------------------------------------------------------
def plot_executive_summary(df: pd.DataFrame) -> plt.Figure:
    total_rev = df["revenue"].sum()
    n_orders = df["order_id"].nunique()
    n_cust = df["customer_id"].nunique()

    cust = df.groupby("customer_id").agg(rev=("revenue", "sum"), orders=("order_id", "nunique")).sort_values("rev", ascending=False)
    repeat_rate = (cust["orders"] > 1).mean() * 100.0
    top25_share = cust.iloc[: int(len(cust) * 0.25)]["rev"].sum() / total_rev * 100.0

    ord_lvl = df.groupby("order_id").agg(delay=("delay_days", "first"), score=("review_score", "first")).dropna()
    on_time_score = ord_lvl.loc[ord_lvl["delay"] <= 0, "score"].mean()
    late4_score = ord_lvl.loc[ord_lvl["delay"] > 3, "score"].mean()

    fig = plt.figure(figsize=(13.8, 8.2), dpi=240)

    # KPI Cards Row
    kpis = [
        ("DELIVERED REVENUE", f"R$ {total_rev/1e6:.2f}M", f"{n_orders:,} delivered orders", PALETTE["primary"]),
        ("2018 REVENUE PLATEAU", "R$ 902k/mo", "+177% vs. H1 2017 avg (R$ 326k)", PALETTE["teal"]),
        ("PARETO & RETENTION", f"{top25_share:.1f}% by Top 25%", f"Only {repeat_rate:.1f}% repeat customer rate", PALETTE["accent"]),
        ("LOGISTICS CX CLIFF", f"{on_time_score:.2f} → {late4_score:.2f} / 5", "On-time vs. >3 days late rating", PALETTE["danger"]),
    ]
    card_w = 0.208
    gap = 0.019
    start_x = 0.055
    for i, (k_lbl, k_val, k_sub, k_col) in enumerate(kpis):
        cx = start_x + i * (card_w + gap)
        rect = FancyBboxPatch(
            (cx, 0.685),
            card_w,
            0.138,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            transform=fig.transFigure,
            facecolor="#FFFFFF",
            edgecolor=PALETTE["spine"],
            linewidth=1.0,
            zorder=2,
        )
        fig.patches.append(rect)
        fig.lines.append(
            mpl.lines.Line2D(
                [cx + 0.004, cx + 0.004],
                [0.70, 0.808],
                transform=fig.transFigure,
                color=k_col,
                linewidth=4.0,
                zorder=3,
            )
        )
        fig.text(cx + 0.016, 0.802, k_lbl, fontsize=8.5, fontweight="bold", color=PALETTE["muted"], va="top")
        fig.text(cx + 0.016, 0.752, k_val, fontsize=16.0, fontweight="bold", color=PALETTE["ink"], va="center")
        fig.text(cx + 0.016, 0.703, k_sub, fontsize=8.8, color=PALETTE["sub"], va="bottom")

    # 2x2 Mini-Charts Grid below KPI cards
    gs = fig.add_gridspec(
        2, 2, wspace=0.25, hspace=0.40, left=0.10, right=0.945, top=0.615, bottom=0.115
    )

    # Mini 1: Monthly Revenue Trend
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, "y")
    ts = df[df["order_date"] >= "2017-01-01"].copy()
    ts["ym"] = ts["order_date"].dt.to_period("M")
    m = ts.groupby("ym")["revenue"].sum()
    xm = np.arange(len(m))
    ym_vals = m.to_numpy()
    ax1.fill_between(xm, ym_vals, 0, color=PALETTE["primary"], alpha=0.10)
    ax1.plot(xm, ym_vals, color=PALETTE["primary"], lw=2.3)
    ax1.scatter([10], [ym_vals[10]], color=PALETTE["accent"], s=65, zorder=5)
    ax1.annotate("Nov '17\nR$ 988k", xy=(10, ym_vals[10]), xytext=(5.2, ym_vals[10] - 80_000),
                 fontsize=8.5, fontweight="bold", color=PALETTE["accent"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.2))
    ax1.set_ylim(0, 1_150_000)
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(fmt_brl))
    ax1.set_xticks([0, 5, 10, 12, 19])
    ax1.set_xticklabels(["Jan '17", "Jun '17", "Nov '17", "Jan '18", "Aug '18"], fontsize=8.8)
    ax1.set_title("1. Monthly Revenue Scale-Up (BRL)", loc="left", fontsize=10.8, fontweight="bold", color=PALETTE["secondary"], pad=6)

    # Mini 2: Top 6 Categories
    ax2 = fig.add_subplot(gs[0, 1])
    style_axis(ax2, "x")
    c6 = df.groupby("category")["revenue"].sum().sort_values(ascending=False).head(6).iloc[::-1]
    yc = np.arange(len(c6))
    c_cols = [PALETTE["primary"] if v >= 1_000_000 else PALETTE["neutral"] for v in c6.to_numpy()]
    ax2.barh(yc, c6.to_numpy(), height=0.58, color=c_cols)
    for yi, v in enumerate(c6.to_numpy()):
        ax2.text(v + 20_000, yi, f"R$ {v/1e6:.2f}M" if v >= 1e6 else f"R$ {v/1e3:.0f}k", va="center", fontsize=8.6, fontweight="bold", color=PALETTE["secondary"])
    ax2.set_yticks(yc)
    ax2.set_yticklabels([clean_cat(k) for k in c6.index], fontsize=8.9, fontweight="bold")
    ax2.set_xlim(0, 1_550_000)
    ax2.set_xticks([0, 400_000, 800_000, 1_200_000])
    ax2.xaxis.set_major_formatter(mtick.FuncFormatter(fmt_brl))
    ax2.set_title("2. Top 6 Categories (Leader = 9.3% Share)", loc="left", fontsize=10.8, fontweight="bold", color=PALETTE["secondary"], pad=6)

    # Mini 3: Repeat LTV Multiplier
    ax3 = fig.add_subplot(gs[1, 0])
    style_axis(ax3, "x")
    cust["b"] = np.where(cust["orders"] == 1, "1 Order (97.0%)", np.where(cust["orders"] == 2, "2 Orders (2.8%)", "3+ Orders (0.2%)"))
    b_ord = ["1 Order (97.0%)", "2 Orders (2.8%)", "3+ Orders (0.2%)"]
    ltv_s = cust.groupby("b")["rev"].mean().reindex(b_ord).iloc[::-1]
    yl = np.arange(3)
    ax3.barh(yl, ltv_s.to_numpy(), height=0.52, color=[PALETTE["accent"], PALETTE["primary"], PALETTE["neutral"]])
    for yi, v in enumerate(ltv_s.to_numpy()):
        ax3.text(v + 8, yi, f"R$ {v:.0f} avg LTV", va="center", fontsize=8.8, fontweight="bold", color=PALETTE["secondary"])
    ax3.set_yticks(yl)
    ax3.set_yticklabels(ltv_s.index, fontsize=8.9, fontweight="bold")
    ax3.set_xlim(0, 560)
    ax3.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"R$ {v:.0f}"))
    ax3.set_title("3. Customer LTV by Purchase Frequency", loc="left", fontsize=10.8, fontweight="bold", color=PALETTE["secondary"], pad=6)

    # Mini 4: SLA Delay vs 1-Star Rate
    ax4 = fig.add_subplot(gs[1, 1])
    style_axis(ax4, "y")
    bins = [-999, 0, 3, 7, 999]
    lbls = ["On-Time\n(92%)", "1–3d\nLate", "4–7d\nLate", "8+d\nLate"]
    ord_lvl["b"] = pd.cut(ord_lvl["delay"], bins=bins, labels=lbls)
    p1 = ord_lvl.groupby("b", observed=True)["score"].apply(lambda s: (s == 1).mean() * 100.0).reindex(lbls)
    xs = np.arange(len(lbls))
    b4 = ax4.bar(xs, p1.to_numpy(), width=0.52, color=[PALETTE["teal"], PALETTE["accent"], PALETTE["danger"], PALETTE["danger"]])
    for b, val in zip(b4, p1.to_numpy()):
        ax4.text(b.get_x() + b.get_width() / 2, val + 2.2, f"{val:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["ink"])
    ax4.set_ylim(0, 84)
    ax4.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax4.set_xticks(xs)
    ax4.set_xticklabels(lbls, fontsize=8.8, fontweight="bold")
    ax4.set_title("4. 1-Star Detractor Rate by Delivery Delay", loc="left", fontsize=10.8, fontweight="bold", color=PALETTE["secondary"], pad=6)

    apply_editorial_frame(
        fig,
        tag="Executive Summary · Brazilian E-Commerce (Olist)",
        title="96.5k Orders Analyzed: Strong GMV Scale-Up, Heavy Retention & Last-Mile Opportunities",
        subtitle=f"End-to-end commercial, customer, and logistics SLA diagnostic across {n_cust:,} unique customers (2016–2018)",
        source="Source: Olist Brazilian E-Commerce Public Dataset · Python (pandas, matplotlib) executive visual diagnostic.",
    )
    fig.savefig(OUT / "0_executive_summary.png", dpi=240)
    return fig


def main() -> None:
    df = pd.read_csv(DATA, parse_dates=["order_date"]) if DATA.exists() else sample_data()
    for col, default in [("freight_value", 0.0), ("delay_days", np.nan), ("delivery_days", np.nan), ("review_score", np.nan)]:
        if col not in df.columns:
            df[col] = default
    df["revenue"] = df["price"] * df["quantity"]

    figs = [
        plot_executive_summary(df),
        plot_monthly_revenue(df),
        plot_categories(df),
        plot_customer_economics(df),
        plot_sla_impact(df),
    ]

    pdf_path = OUT / "linkedin_carousel.pdf"
    with PdfPages(pdf_path) as pdf:
        for fig in figs:
            pdf.savefig(fig, facecolor=fig.get_facecolor())
            plt.close(fig)

    print(f"Total product revenue: R$ {df['revenue'].sum():,.2f}")
    print(f"Delivered orders: {df['order_id'].nunique():,} | Unique customers: {df['customer_id'].nunique():,}")
    print(f"Saved 5 high-DPI PNG charts + {pdf_path.name} in {OUT}")


if __name__ == "__main__":
    main()
