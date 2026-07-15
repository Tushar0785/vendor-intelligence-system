import joblib
from pathlib import Path
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "Invoice Flagging" / "models" / "predict_flag_invoice.pkl"
SCALER_PATH = Path(__file__).resolve().parent.parent / "Invoice Flagging" / "models" / "stdscaler.pkl"

def load_model(model_path: str = MODEL_PATH):
    with open(model_path, 'rb') as f:
        model = joblib.load(f)
    return model

def load_scaler(scaler_path: str = SCALER_PATH):
    with open(scaler_path, 'rb') as f:
        scaler = joblib.load(f)
    return scaler

def predict_invoice_flag(input_data):
    model = load_model()
    scaler = load_scaler()
    input_df = pd.DataFrame(input_data)
    input_scaled = scaler.transform(input_df)
    input_df['Predicted_Flag'] = model.predict(input_scaled)
    return input_df

if __name__=='__main__':
     
    # sample input
    sample_input = {
    'invoice_quantity': 150,
    'invoice_dollars': 7000,
    'invoice_freight': 150,
    'total_item_quantity': 100,
    'total_item_dollars': 5000
    }
    prediction = predict_invoice_flag(sample_input)
    print(prediction)