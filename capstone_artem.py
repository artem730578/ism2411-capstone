# ISM2411 Capstone - Shipping & Delivery Analysis
# Author: Artem Chernyshev
# Date:   December 2026
#
# Business Questions:
#   1. (to be added)
#   2. (to be added)
#   3. (to be added)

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