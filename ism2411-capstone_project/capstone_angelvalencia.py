"""
ISM2411 Capstone — Accounts Payable Ledger Analysis
Author: Angel Valencia
Date: 12/06/2026

Business Questions:
  1. Which vendors get paid late most often?
  2. Which departments spend the most money and on what?
  3. Does spending jump at the start of the fiscal year, or the end of the fiscal year?

AI Disclosure: I confirm that I have used AI tools (Copilot) to assist in writing the correct commands and syntax for this code.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
data_file = "data/capstone_accounting.csv"
df = pd.read_csv(data_file)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names for easier access and readability
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns)

# Drop rows missing essential identifiers
# Reason: Invoice date is required to analyze payment timelines and trends.
df = df.dropna(subset=["invoice_date"])

# Parse invoice_date — coerce bad dates to NaT
# Reason: dataset contains invalid dates that must be standardized
df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")

# Drop rows with invalid dates
# Reason: invalid dates cannot be used for time-based analysis
df = df.dropna(subset=["invoice_date"])
print(df["invoice_date"].isna().sum())

# Fix amount : strip "$" and ",", convert to float
# Reason: amount is a string with currency formatting, which must become numeric in order to analyze revenue and spending.
df["amount"] = df["amount"].str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False).astype(float)
print(df["amount"].dtypes)
print(df["amount"].head())

# Exclude negative (amounts) from analysis
# Reason: business questions focus on spending, and payment times, not refunds or credits.
df = df[df["amount"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real value, in this case (days_to_pay) has a max of 9999, which is impossible for a real invoice.
print(df.describe())
df = df[df["days_to_pay"] != 9999]
print(df.describe())

# Fill missing days_to_pay with median
# Reason: only a small number of rows are missing from days_to_pay, and the median is a reasonable estimate for those missing values.
df["days_to_pay"] = df["days_to_pay"].fillna(df["days_to_pay"].median())
print(df.isnull().sum()) #verified that there are no more missing values for days_to_pay

# Fix category typos: case and spaces first, then the misspellings
# that value_counts() shows
# Reason: categories must be standardized and have consistent spelling and capitalization for accurate grouping and analysis.
df["expense_category"] = df["expense_category"].str.strip().str.title()
df["expense_category"] = df["expense_category"].replace(
    {"Office Suplies": "Office Supplies", "Sofware": "Software"}
)
print(df["expense_category"].value_counts()) #Checks to make sure there arent any more variations of spelling for the categories

# Remove duplicates
# Reason: duplicates invoices can distort analysis and lead to incorrect conclusions and/or double counting of spending.
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# Fill in blank department names with "Unknown"
# Reason: some invoices are missing department names, and we want to include them in the analysis rather than dropping them, so we will fill in the missing values with "Unknown".
df["department"] = df["department"].fillna("Unknown")
print(df.isnull().sum()) #verified that there are no more missing values for department

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Create time-based columns for analysis
# Reason: month and quarter are useful for analyzing trends over time, and can help answer business questions about spending patterns which will be useful for business question 3.
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
# Display summary statistics for numerical columns
# Reason: descriptive statistics provide an overview of the cleaned dataset, and help identify any remain ing anomalies or outliers before analysis.
print("\nDescriptive stats (clean):")
print(df.describe())

# Summarize spending by department
# Reason: provides insight into which departments are responsible for the most spending, which can help answer business question 2.
print("\nSpending by department:")
print(df.groupby("department")["amount"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which vendors get paid late most often?

# Create a new column to identify late payments (30 days or more)
# Reason: this will help me identify which vendors are associated with late payments.
df["late_payment"] = (df["days_to_pay"] >= 30)
# Now we want to count the number of late payments by vendor, and sort them in descending order
late_vendor_counts = df[df["late_payment"]].groupby("vendor").size().sort_values(ascending=False)

# Create a bar chart
# Reason: We will create a bar chart because it will better to visualize the vendor late payment counts and compare them to each other.
plt.figure(figsize=(10,6))
late_vendor_counts.head(10).plot(kind="bar")
plt.title("Top Vendors with Late Payments")
plt.xlabel("Vendor")
plt.ylabel("Number of Late Payments")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/late_payments_by_vendor.png")
# I found that RedFern Equipment has the highest number of late payments followed by Ironwood Machinery with a little over 250 late payments each.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which departments spend the most money and on what?

# Calculate spending by department and category
# Reason: this will help me identify which departments are responsible for the most spending, and what they are spending on.
department_spending = df.groupby("department")["amount"].sum().sort_values(ascending=False)

# Create a bar chart for department spending
plt.figure(figsize=(10,6))
department_spending.plot(kind="bar")
plt.title("Total Spending by Department")
plt.xlabel("Department")
plt.ylabel("Total Spending in millions ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/department_spending.png")

# Now we want to calculate spending  by expense cateogry and department
# Reason: Grouping by both department and expense category will help us understand what each department is spending on, which is important for answering business question 2.
department_category_spending = df.groupby(["department", "expense_category"])["amount"].sum().unstack().fillna(0)
plt.figure(figsize=(12,8))
department_category_spending.plot(kind="bar", stacked=True) 
plt.title("Spending by Department and Expense Category")
plt.xlabel("Department")
plt.ylabel("Total Spending in millions ($)")
plt.legend(title="Expense Category", bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig("charts/department_category_spending.png")
# I found that the IT department spends the most money, most of it on software, whereas the second biggest spender (marketing) spends the most on marketing.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Does spending jump at the start of the fiscal year, or the end of the fiscal year?
# Calculate spending by month
# Reason we want to find out which month has the highest spending, and if there is a pattern of increased spending at the start or end of the fiscal year.
monthly_spending = (df.groupby("month")["amount"].sum().sort_index())

# Create a line chart
# Reason: A line chart will help visualize the trend of spending over the months, making it easier to identify any spikes or patterns in spending.
plt.figure(figsize=(10,6))
plt.plot(monthly_spending.index, monthly_spending.values, marker='o')
plt.title("Monthly Spending Trends")
plt.xlabel("Month")
plt.ylabel("Total Spending in millions ($)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig("charts/monthly_spending_trends.png")
# I found that spending tends to be higher at the beginning of the year in January, however December has the second highest spending.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
# Save the new clean dataset onto a new file for future analysis
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")