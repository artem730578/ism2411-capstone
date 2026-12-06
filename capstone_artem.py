# ISM2411 Capstone - Shipping & Delivery Analysis
# Author: Artem Chernyshev
# Date:   December 2026
#
# Business Questions:
#   1. Which carrier is late most often, and is the cheapest carrier worth it?
#   2. Which warehouse ships late most often, and in which months?
#   3. How much freight was refunded under the on-time guarantee, and by which carrier?

# AI Disclosure: I used AI to assist me with code formatting and some light assist on errors.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD
DATA_FILE = "data/capstone_shipments.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# Data quality issues observed before cleaning:
# 1. Column names have spaces and capitals (Ship Date, Freight Cost).
# 2. Ship Date is stored as text and has 19 blanks.
# 3. Warehouse has 126 blank cells.
# 4. Carrier has typos: wrong capitals (gulf parcel, GULF PARCEL), extra
#    spaces (" Swift Line Freight", "gulf  parcel") and misspellings
#    (Costal Express).
# 5. Order Value and Freight Cost are money stored as text with "$" and ",".
#    A negative Freight Cost is a refund under the on-time guarantee.
# 6. Actual Days has 99 blanks (delivery time not recorded).
# 7. Units has a max of 9999, which is a placeholder, not a real shipment.
# 8. There may be exact duplicate rows.

# 2. CLEAN
# Document every decision with a comment explaining WHY.

# Standardize column names so they are easy to use in code
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Fix carrier typos: remove extra spaces and fix capitals first
df["carrier"] = (
    df["carrier"]
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.title()
)
print(df["carrier"].value_counts())


# Fix the misspelling that strip/title cannot fix
df["carrier"] = df["carrier"].replace({"Costal Express": "Coastal Express"})
print(df["carrier"].value_counts())

# Drop rows without a ship date
# Reason: a shipment without a date cannot be placed in a month or season
df = df.dropna(subset=["ship_date"])

# Parse ship_date, bad formats become NaT
df["ship_date"] = pd.to_datetime(df["ship_date"], errors="coerce")
print("Dates that became NaT:", df["ship_date"].isna().sum())
# Reason: rows with unreadable dates cannot be used in the monthly analysis
df = df.dropna(subset=["ship_date"])

# Fill missing warehouse with "Unknown"
# Reason: the shipment is still real and useful for carrier and cost analysis;
# guessing a warehouse would create fake data
df["warehouse"] = df["warehouse"].fillna("Unknown")

# Money stored as text: strip "$" and "," and convert to float
# A negative freight_cost is a refund under the carrier's on-time guarantee,
# so those rows are real money and are kept
for col in ["order_value", "freight_cost"]:
    df[col] = (
        df[col]
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

# Remove impossible values that describe() reveals
# Reason: 9999 units is a placeholder someone typed, not a real shipment
df = df[df["units"] != 9999]

# actual_days blanks are left as missing on purpose
# Reason: filling them would invent delivery times and change the late rate;
# late analysis only uses shipments where the delivery time was recorded

# Remove exact duplicate rows
# Reason: a duplicate is the same shipment entered twice and would be counted twice
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# 3. DERIVED COLUMNS 
df["days_late"] = df["actual_days"] - df["promised_days"]
df["is_late"] = df["actual_days"] > df["promised_days"]
df["month"] = df["ship_date"].dt.month

# 4. DESCRIPTIVE SUMMARY 
print("\nDescriptive stats (clean):")
print(df.describe())


# Extra check of the money columns and units
print(df[["units", "order_value", "freight_cost", "promised_days"]].describe())
print("Shipments with 0 units:", (df["units"] == 0).sum())
print("Refunded freight (negative cost):", (df["freight_cost"] < 0).sum())


# Remove shipments with 0 units
# Reason: a shipment with no goods is impossible, it is a data entry error
df = df[df["units"] > 0]
print("Final clean shape:", df.shape)

# 5. SAVE CLEAN DATA
df.to_csv("data/clean_data.csv", index=False)
print("Clean data saved to data/clean_data.csv")


# 6. BUSINESS QUESTION 1
# Q1: Which carrier is late most often, and is the cheapest carrier worth it?
# Late rate only uses shipments where actual_days was recorded.
print("\n-- Q1: Carrier late rate and cost --")
recorded = df.dropna(subset=["actual_days"])
q1 = recorded.groupby("carrier").agg(
    shipments=("shipment_id", "count"),
    late_rate=("is_late", "mean"),
    avg_days_late=("days_late", "mean"),
)
q1["late_rate"] = (q1["late_rate"] * 100).round(1)
q1["avg_freight_cost"] = df.groupby("carrier")["freight_cost"].mean().round(2)
q1 = q1.sort_values("late_rate", ascending=False)
print(q1)

plt.figure(figsize=(9, 5))
plt.bar(q1.index, q1["late_rate"], color="steelblue")
plt.title("Late Delivery Rate by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Late Shipments (%)")
plt.tight_layout()
plt.savefig("charts/q1_late_rate_by_carrier.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding: Gulf Parcel is late on 38.3% of shipments, 5 times more often than
# Coastal Express (7.3%), even though its average freight cost ($50.39) is only
# $5 more than the cheapest carrier. Swift Line Freight is the cheapest ($45.11)
# and is late only 16.5% of the time, so the cheapest carrier is worth it.


# 7. BUSINESS QUESTION 2
# Q2: Which warehouse ships late most often, and in which months?
# Unknown warehouse rows are left out because they cannot be compared.
print("\n-- Q2: Late rate by warehouse and month --")
wh = recorded[recorded["warehouse"] != "Unknown"]
q2_total = (wh.groupby("warehouse")["is_late"].mean() * 100).round(1)
print(q2_total.sort_values(ascending=False))

q2 = (wh.pivot_table(index="month", columns="warehouse",
                     values="is_late", aggfunc="mean") * 100).round(1)
print(q2)

plt.figure(figsize=(10, 5))
for w in q2.columns:
    plt.plot(q2.index, q2[w], marker="o", label=w)
plt.xticks(range(1, 13))
plt.title("Late Delivery Rate by Warehouse and Month")
plt.xlabel("Month (1 = January, 12 = December)")
plt.ylabel("Late Shipments (%)")
plt.legend(title="Warehouse")
plt.tight_layout()
plt.savefig("charts/q2_late_rate_by_warehouse_month.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: Dallas is the worst warehouse with 26.3% late shipments, versus
# 17.8% for Atlanta. Every warehouse gets worse in November and December
# (holiday peak), and Dallas reaches 39.8% late in December.

# 8. BUSINESS QUESTION 3
# Q3: How much freight was refunded under the on-time guarantee, and by which carrier?
# A negative freight_cost is a refund, so the refund amount is its absolute value.
print("\n-- Q3: Freight refunds by carrier --")
refunds = df[df["freight_cost"] < 0]
q3 = refunds.groupby("carrier").agg(
    refunds=("shipment_id", "count"),
    refunded_amount=("freight_cost", lambda x: round(-x.sum(), 2)),
).sort_values("refunded_amount", ascending=False)
q3["share_pct"] = (q3["refunded_amount"] / q3["refunded_amount"].sum() * 100).round(1)
print(q3)
print("Total refunded:", round(-refunds["freight_cost"].sum(), 2))

plt.figure(figsize=(9, 5))
plt.bar(q3.index, q3["refunded_amount"], color="steelblue")
plt.title("Freight Refunded Under On-Time Guarantee by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Refunded Freight ($)")
plt.tight_layout()
plt.savefig("charts/q3_refunds_by_carrier.png", dpi=150, bbox_inches="tight")
plt.close()
# Finding: $20,691.92 of freight was refunded under on-time guarantees.
# Swift Line Freight refunded $14,298.78 (69.1%) and Coastal Express $6,393.14
# (30.9%). Gulf Parcel, the carrier that is late most often (38.3%), refunded
# nothing, so its late shipments cost the company money with no compensation.