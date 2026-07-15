import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

def load_invoice_data():
    # conn = sqlite3.connect(r'C:\Users\Tusar Krishna Biswas\Documents\Project1\data\inventory.db')
    conn = sqlite3.connect(Path(__file__).resolve().parent.parent / "data" / "inventory.db")

    query = """
    WITH purchases_agg_df AS (
    SELECT
        p.PONumber,
        COUNT(distinct p.Brand) AS total_brands,
        SUM(p.Quantity) AS total_item_quantity,
        SUM(p.Dollars) AS total_item_dollars,
        AVG(julianday(p.ReceivingDate) - julianday(p.PODate)) AS avg_receiving_delay
    FROM purchases p
    GROUP BY p.PONumber
    )

    SELECT
        vi.Quantity AS invoice_quantity,
        vi.Dollars AS invoice_dollars,
        vi.Freight AS invoice_freight,
        (julianday(vi.InvoiceDate)-julianday(vi.PODate)) AS days_po_to_invoice,
        (julianday(vi.PayDate)-julianday(vi.InvoiceDate)) AS days_to_pay,
        pa.total_brands,
        pa.total_item_quantity,
        pa.total_item_dollars,
        pa.avg_receiving_delay

    FROM vendor_invoice AS vi
    LEFT JOIN purchases_agg_df pa
        ON vi.PONumber = pa.PONumber
    """

    df=pd.read_sql_query(query, conn)
    conn.close()
    return df

def create_invoice_risk_label(row):
  if abs(row['invoice_dollars']-row['total_item_dollars'])>5:
    return 1
  if row['avg_receiving_delay']>10:
    return 1

  return 0

def apply_lables(df):
  df['flag_invoice'] = df.apply(create_invoice_risk_label, axis=1)
  return df

def split_data(df, features, target):
  X = df[features]
  y = df[target]

  return train_test_split(X, y , test_size=0.2, random_state=42)

def scale_features(X_train, X_test):
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  scaler_dir = Path('models')
  scaler_dir.mkdir(exist_ok=True)
  scaler_path = scaler_dir / 'stdscaler.pkl'
  joblib.dump(scaler, scaler_path)

  return X_train_scaled, X_test_scaled