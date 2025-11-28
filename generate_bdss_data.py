# generate_bdss_data.py
"""
Generates synthetic datasets for a Business Decision Support System (BDSS).
Creates: products.csv, stores.csv, sales.csv, reviews.csv
Saves files into data/<YYYY-MM-DD>/ directory.

Usage example:
    python generate_bdss_data.py --days 365 --n_products 100 --n_stores 5
"""

import os
import argparse
from datetime import datetime, timedelta
import random
import math

import numpy as np
import pandas as pd
from faker import Faker
from dateutil.relativedelta import relativedelta
from tqdm import tqdm

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)


def make_output_folder():
    today = datetime.now().strftime("%Y-%m-%d")
    outdir = os.path.join("data", today)
    os.makedirs(outdir, exist_ok=True)
    return outdir


def generate_products(n_products=100):
    categories = [
        "Electronics", "Home & Kitchen", "Clothing", "Beauty", "Sports",
        "Grocery", "Toys", "Automotive", "Books", "Stationery"
    ]
    products = []
    for pid in range(1, n_products + 1):
        category = random.choice(categories)
        # make a human-friendly product name: adjective + noun
        name = f"{fake.color_name()} {fake.word().capitalize()} {random.choice(['Pro','Max','Plus','Lite',''])}".strip()
        base_price = round(float(np.random.lognormal(mean=3.5, sigma=0.8)), 2)  # skewed price distribution
        products.append({
            "product_id": pid,
            "product_name": name,
            "category": category,
            "base_price": base_price
        })
    df = pd.DataFrame(products)
    return df


def generate_stores(n_stores=5):
    regions = ["North", "South", "East", "West", "Central"]
    cities = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad"]
    stores = []
    for sid in range(1, n_stores + 1):
        city = random.choice(cities)
        stores.append({
            "store_id": sid,
            "store_name": f"{city} Store {sid}",
            "city": city,
            "region": random.choice(regions),
            # store size can influence demand later
            "store_size": random.choice(["Small", "Medium", "Large"])
        })
    df = pd.DataFrame(stores)
    return df


def seasonal_factor(day_of_year):
    # simple yearly seasonality: use two sin waves + weekly pattern
    return 1.0 + 0.15 * math.sin(2 * math.pi * day_of_year / 365.0) + 0.08 * math.sin(4 * math.pi * day_of_year / 365.0)


def weekday_factor(weekday):
    # weekdays: Mon=0..Sun=6; weekends slightly higher
    return 1.1 if weekday in (5, 6) else 0.95


def generate_sales(products_df, stores_df, days=365, start_date=None, promo_pct=0.06):
    """
    Generates daily sales records for each store×product for `days` days.
    promo_pct - fraction of store-product-days that have a promotion
    """
    if start_date is None:
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days - 1)
    else:
        start_date = pd.to_datetime(start_date).date()
    dates = [start_date + timedelta(days=i) for i in range(days)]

    rows = []
    # per-product base demand scale (mean daily units)
    product_base = {
        pid: max(0.01, np.random.gamma(shape=2.0, scale=1.5))  # gamma for positive skew
        for pid in products_df["product_id"].tolist()
    }

    for current_date in tqdm(dates, desc="Generating sales"):
        doy = current_date.timetuple().tm_yday
        for _, store in stores_df.iterrows():
            # store multiplier by size
            size_mult = {"Small": 0.6, "Medium": 1.0, "Large": 1.6}[store["store_size"]]
            for _, prod in products_df.iterrows():
                pid = prod["product_id"]
                # baseline expected units
                expected = product_base[pid] * size_mult
                # add seasonal and weekday factors
                expected *= seasonal_factor(doy) * weekday_factor(current_date.weekday())
                # price sensitivity: higher price -> slightly lower demand
                price = prod["base_price"]
                expected *= (1.0 / (1.0 + 0.02 * math.log1p(price)))
                # random trending: small daily drift
                trend = 1.0 + np.random.normal(loc=0.0, scale=0.002)
                expected *= trend
                # promotions: occasional spikes
                promo_flag = 1 if random.random() < promo_pct else 0
                if promo_flag:
                    expected *= random.uniform(1.8, 3.0)
                # convert to integer sales with noise
                sales = np.random.poisson(lam=max(0.0, expected))
                # stock levels: roughly sales + some buffer
                stock_level = max(0, int(sales + np.random.poisson(lam=5)))
                rows.append({
                    "date": current_date.isoformat(),
                    "store_id": store["store_id"],
                    "product_id": pid,
                    "sales": int(sales),
                    "price": round(price, 2),
                    "promo_flag": promo_flag,
                    "stock_level": stock_level
                })
    df = pd.DataFrame(rows)
    return df


def generate_review_texts(n_reviews, products_df, start_date, end_date):
    """
    Create synthetic review texts using templates and sentiment words.
    Returns DataFrame with date, product_id, rating (1-5), review_text, sentiment_score
    sentiment_score: numeric [-1, 1] roughly aligned with rating
    """
    positive_words = ["excellent", "love", "perfect", "high quality", "very useful", "recommended", "amazing"]
    neutral_words = ["okay", "average", "decent", "as expected", "works", "fine"]
    negative_words = ["poor", "terrible", "broke", "disappointed", "low quality", "not worth", "bad"]

    templates_pos = [
        "I absolutely {w} this {cat}. {extra}",
        "Very {w} product. {extra}",
        "{extra} I {w} it and will buy again."
    ]
    templates_neg = [
        "Very {w} experience with this {cat}. {extra}",
        "I am {w} with the product. {extra}",
        "{extra} This is {w} and not recommended."
    ]
    templates_neu = [
        "The {cat} is {w}. {extra}",
        "It works {w}, nothing special. {extra}",
        "{extra} It's okay for the price."
    ]

    product_ids = products_df["product_id"].tolist()
    categories = products_df.set_index("product_id")["category"].to_dict()

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    days_range = (end - start).days + 1

    rows = []
    for _ in range(n_reviews):
        pid = random.choice(product_ids)
        cat = categories[pid]
        # date uniform in range
        rand_day = start + timedelta(days=random.randint(0, max(0, days_range-1)))
        # choose sentiment by sampling a rating distribution
        # skew to more positive ratings as in many e-commerce datasets
        rating = np.random.choice([1,2,3,4,5], p=[0.05,0.05,0.15,0.35,0.40])
        if rating >= 4:
            w = random.choice(positive_words)
            tmpl = random.choice(templates_pos)
            sentiment_score = round(np.random.uniform(0.4, 1.0), 3)
        elif rating == 3:
            w = random.choice(neutral_words)
            tmpl = random.choice(templates_neu)
            sentiment_score = round(np.random.uniform(-0.05, 0.4), 3)
        else:
            w = random.choice(negative_words)
            tmpl = random.choice(templates_neg)
            sentiment_score = round(np.random.uniform(-1.0, -0.05), 3)

        extra = random.choice([
            "Delivery was fast.", "Packaging was poor.", "Good value for money.",
            "Stopped working after a week.", "Customer service helped quickly.",
            "Colors look slightly different from photos.", "Works as described."
        ])
        text = tmpl.format(w=w, cat=cat.lower(), extra=extra)
        rows.append({
            "date": rand_day.date().isoformat(),
            "product_id": pid,
            "rating": int(rating),
            "review_text": text,
            "sentiment_score": sentiment_score
        })
    df = pd.DataFrame(rows)
    return df


def main(args):
    outdir = make_output_folder()
    print("Output folder:", outdir)

    print("Generating products...")
    products_df = generate_products(n_products=args.n_products)
    products_df.to_csv(os.path.join(outdir, "products.csv"), index=False)
    print(f"Saved products.csv ({len(products_df)} rows)")

    print("Generating stores...")
    stores_df = generate_stores(n_stores=args.n_stores)
    stores_df.to_csv(os.path.join(outdir, "stores.csv"), index=False)
    print(f"Saved stores.csv ({len(stores_df)} rows)")

    print("Generating sales (this may take a while)...")
    sales_df = generate_sales(products_df, stores_df, days=args.days, promo_pct=args.promo_pct)
    sales_df.to_csv(os.path.join(outdir, "sales.csv"), index=False)
    print(f"Saved sales.csv ({len(sales_df)} rows)")

    # reviews: approximate number of reviews relative to total sales
    # default: 0.5% of total sales rows produce a review record (can adjust)
    n_reviews = max(500, int(len(sales_df) * args.review_ratio))
    print(f"Generating {n_reviews} reviews...")
    start_date = (datetime.now().date() - timedelta(days=args.days - 1)).isoformat()
    end_date = datetime.now().date().isoformat()
    reviews_df = generate_review_texts(n_reviews, products_df, start_date, end_date)
    reviews_df.to_csv(os.path.join(outdir, "reviews.csv"), index=False)
    print(f"Saved reviews.csv ({len(reviews_df)} rows)")

    # quick stats
    print("\nDataset summary:")
    print("Products:", len(products_df))
    print("Stores:", len(stores_df))
    print("Sales rows:", len(sales_df))
    print("Reviews:", len(reviews_df))
    print("Files saved to:", outdir)
    print("Example rows from sales:")
    print(sales_df.head().to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate BDSS synthetic datasets")
    parser.add_argument("--n_products", type=int, default=100, help="Number of products to generate")
    parser.add_argument("--n_stores", type=int, default=5, help="Number of stores to generate")
    parser.add_argument("--days", type=int, default=365, help="Number of past days of sales to generate")
    parser.add_argument("--promo_pct", type=float, default=0.06, help="Fraction of store-product-days with promotions")
    parser.add_argument("--review_ratio", type=float, default=0.005, help="Fraction of sales rows that become reviews (approx)")
    args = parser.parse_args()
    main(args)
