# E-commerce Sales Analysis (Olist) | Análise de Vendas de E-commerce

**EN:** End-to-end analysis of ~96k delivered orders from the public Brazilian Olist dataset (2016–2018): revenue trends, top categories and customer concentration. Built with Python (pandas, seaborn).
**PT:** Análise de ~96 mil pedidos entregues do dataset público da Olist (2016–2018): tendência de receita, categorias e concentração de clientes.

## Key findings / Principais resultados
- **Revenue:** R$ 13.2M in delivered orders; peak in **Nov 2017 (Black Friday)**.
- **Categories:** fragmented. Top category (health & beauty) is only **9%** of revenue.
- **Concentration:** top 25% of customers generate **63%** of revenue.
- **Retention:** only **3%** of customers purchased more than once, a clear repeat-purchase opportunity.

## Charts
![Monthly revenue](images/1_monthly_revenue.png)
![Top categories](images/2_category.png)
![Customer segments](images/3_segments.png)

## How to run / Como rodar
1. Download the dataset from Kaggle: [Brazilian E-Commerce by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and unzip the CSVs into `raw/`.
2. Install and run:
```
pip install pandas matplotlib seaborn numpy
python build_orders.py   # builds data/orders.csv
python analysis.py       # prints metrics and saves charts to images/
```

## Files
- `build_orders.py`: merges raw Olist tables into `data/orders.csv`
- `analysis.py`: analysis and charts
- `images/`: generated charts

## Next steps
Excel PivotTable dashboard, Jupyter notebook version, SQL queries.
