# Brazilian E-Commerce Commercial & Operations Diagnostic (Olist)

![Executive Summary](images/0_executive_summary.png)

**EN:** Executive diagnostic across **96,478 delivered orders** and **93,358 unique customers** (R$ 13.22M in product revenue) from the public Olist Brazilian E-Commerce dataset, covering GMV scaling, category price-volume positioning, customer Pareto/LTV economics, and last-mile logistics SLA impact on customer ratings.

**PT-BR:** Diagnóstico executivo de **96.478 pedidos entregues** e **93.358 clientes únicos** (R$ 13,22 mi em receita de produtos) do dataset público da Olist, cobrindo escala de receita, posicionamento preço vs. volume por categoria, curva de Pareto/LTV de clientes e impacto de atraso logístico (SLA) nas avaliações 1 estrela.

---

## Key Business Insights / Principais Descobertas

### 1. Growth & Structural Baseline Shift
- **Black Friday (Nov/2017)** drove a **+52.4% MoM revenue surge** to **R$ 988k** (7,289 delivered orders).
- Rather than reverting to pre-peak levels, operations stabilized at a **new structural baseline of R$ 902k/month in 2018** (**2.8x** the H1 2017 average of R$ 326k/month).

![Monthly Revenue](images/1_monthly_revenue.png)

### 2. Category Economics: Ticket vs. Volume
- Revenue is highly fragmented across **72 categories**: the **Top 10 represent 62.4%** of revenue, while the #1 category (**Health & Beauty**, R$ 1.23M) holds just **9.3%**.
- Distinct growth levers emerge inside the Top 3: **Watches & Gifts** (#2, R$ 1.17M) wins on **high average ticket (R$ 199/item, 5.9k items)**, whereas **Bed, Bath & Table** (#3, R$ 1.02M) wins on **volume (11.0k items at R$ 93/item)**.

![Category Economics](images/2_category.png)

### 3. Customer Concentration & The 97% Retention Bottleneck
- **Top 10% of customers generate 41.1%** of revenue, and the **Top 25% account for 62.5%** (Pareto concentration).
- **97.0% of customers purchase only once** (only **3.0%** re-order), even though repeat customers deliver **1.8x to 3.1x higher LTV** (R$ 245 for 2 orders; R$ 426 for 3+ orders vs. R$ 138 baseline).

![Customer Economics](images/3_segments.png)

### 4. Last-Mile Logistics SLA & Review Score Cliff
- **92.0% of orders arrive on or before the promised date**, earning an average score of **4.29 / 5** (<7% 1-star reviews).
- **Crossing 3 days late triggers a severe CX cliff**: 1-star detractor ratings jump from **13.8%** (1–3d late) to **53.0%** (4–7d late) and **68.7%** (>15d late), pulling average rating down to **1.73 / 5**.
- **Regional bottleneck:** the **Northeast** faces a **14.1% SLA breach rate** (19.9 days avg transit) — nearly **2x** the Southeast rate (**7.3%**, 10.7 days).

![Logistics SLA Impact](images/4_sla_reviews.png)

---

## Reproducing the Analysis / Como Rodar

1. Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle and extract the CSV files into `raw/`.
2. Build the consolidated dataset and generate all charts + LinkedIn PDF carousel:

```bash
pip install pandas numpy matplotlib
python build_orders.py   # consolidates raw Olist tables -> data/orders.csv
python analysis.py       # outputs 5 high-DPI PNGs + images/linkedin_carousel.pdf
```

## Repository Structure
- `build_orders.py` — ETL pipeline joining orders, items, customers, categories, and review scores into `data/orders.csv`.
- `analysis.py` — Editorial visualization suite (240 DPI PNGs + multi-page PDF carousel).
- `images/` — Generated visual diagnostics (`0_executive_summary.png` through `4_sla_reviews.png` + `linkedin_carousel.pdf`).
