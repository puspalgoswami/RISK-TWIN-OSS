import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# ── Load data ──────────────────────────────────────────────────
df = pd.read_csv('../data/rbi_monthly_stress.csv',
                 parse_dates=['Date'], index_col='Date')

np.random.seed(42)
df['repo_rate']  = 6.5
df['WALR']       = df['repo_rate'] * 1.45 + np.random.normal(0, 0.1, len(df))
df['EMI_stress'] = (df['WALR'] - df['WALR'].mean()) / df['WALR'].std()
df['NPA']        = (
    0.3 * df['EMI_stress'] +
    0.4 * df['payment_stress'] +
    0.3 * (-df['UPI_Vol_MoM'].fillna(0))
).clip(0, 1)

df = df.dropna().reset_index()

print("Dataset shape:", df.shape)
print(df[['Date','payment_stress','EMI_stress','NPA']].tail(10))

# ── Manual Causal Estimation (backdoor adjustment) ─────────────
# DAG: payment_stress -> NPA, controlling for EMI_stress
features = ['payment_stress', 'EMI_stress', 'UPI_Vol_MoM', 'NEFT_Val_YoY']
X = df[features].fillna(0)
y = df['NPA']

model = LinearRegression().fit(X, y)

print("\n── Causal Effect Estimates ──")
for f, coef in zip(features, model.coef_):
    print(f"  {f:25s} → {coef:+.4f}")
print(f"  R² = {model.score(X, y):.4f}")

# ── do() operator: Era Swap ────────────────────────────────────
# Normal 2023 environment
normal = pd.DataFrame([{
    'payment_stress': 0,
    'EMI_stress':     0.0,
    'UPI_Vol_MoM':    0.05,
    'NEFT_Val_YoY':   0.10,
}])

# 2013 Taper Tantrum stress
crisis = pd.DataFrame([{
    'payment_stress': 1,
    'EMI_stress':     2.5,
    'UPI_Vol_MoM':   -0.08,
    'NEFT_Val_YoY':  -0.15,
}])

npa_normal = model.predict(normal)[0]
npa_crisis = model.predict(crisis)[0]

print("\n── Era Swap Result ──")
print(f"  NPA under Normal 2023 macro : {npa_normal:.4f} ({npa_normal*100:.2f}%)")
print(f"  NPA under 2013 Taper Tantrum: {npa_crisis:.4f} ({npa_crisis*100:.2f}%)")
print(f"  Uplift                       : {(npa_crisis-npa_normal)*100:+.2f}%")

# ── Save ───────────────────────────────────────────────────────
df.to_csv('../data/india_causal_data.csv', index=False)
print("\nSaved → ../data/india_causal_data.csv ✅")