import pandas as pd
import numpy as np

df = pd.read_csv('../data/RBI cleaned data.csv', parse_dates=['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Daily → Monthly
df_monthly = df.set_index('Date').resample('MS').sum(numeric_only=True)

# Stress signals
df_monthly['UPI_Vol_MoM']  = df_monthly['UPI_Vol'].pct_change()
df_monthly['UPI_Val_MoM']  = df_monthly['UPI_Val'].pct_change()
df_monthly['NEFT_Val_YoY'] = df_monthly['NEFT_Val'].pct_change(12)
df_monthly['IMPS_Vol_MoM'] = df_monthly['IMPS_Vol'].pct_change()

# Stress flag
df_monthly['payment_stress'] = (
    (df_monthly['UPI_Vol_MoM']  < -0.05) &
    (df_monthly['NEFT_Val_YoY'] <  0.00)
).astype(int)

df_monthly.to_csv('../data/rbi_monthly_stress.csv')
print("Done!")
print(df_monthly[['UPI_Vol','UPI_Vol_MoM','NEFT_Val_YoY','payment_stress']].tail(12))