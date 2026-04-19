import pandas as pd
import requests

# ── RBI DBIE API fetch ─────────────────────────────────────────
def fetch_rbi(series_id, label):
    url = f"https://api.rbi.org.in/api/v1/timeseries/{series_id}"
    headers = {"accept": "application/json"}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        data = r.json()
        df = pd.DataFrame(data['data'])
        df.columns = ['Date', label]
        df['Date'] = pd.to_datetime(df['Date'])
        df[label] = pd.to_numeric(df[label], errors='coerce')
        return df.set_index('Date')
    except Exception as e:
        print(f"  Could not fetch {label}: {e}")
        return pd.DataFrame()

# ── Load payment stress signal ─────────────────────────────────
stress = pd.read_csv('../data/rbi_monthly_stress.csv',
                     parse_dates=['Date'], index_col='Date')

stress = stress[['UPI_Vol', 'UPI_Vol_MoM', 'NEFT_Val_YoY',
                 'IMPS_Vol_MoM', 'payment_stress']]

print("Payment stress loaded:", stress.shape)
print(f"Stress months: {stress['payment_stress'].sum()}")

# ── Save combined (add RBI macro when API available) ───────────
stress.to_csv('../data/india_environment.csv')
print("\nSaved → ../data/india_environment.csv")
print(stress.tail(5))