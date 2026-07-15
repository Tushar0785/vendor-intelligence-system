import joblib
from pathlib import Path
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "Freight cost prediction" / "models" / "predict_freight_model.pkl"

def load_model(model_path: str = MODEL_PATH):
    with open(model_path, 'rb') as f:
        model = joblib.load(f)
    return model

def predict_freight_cost(input_data):
    model = load_model()
    input_df = pd.DataFrame(input_data)
    input_df['Predicted_Freight'] = model.predict(input_df).round()
    return input_df

if __name__=='__main__':

    # sample input
    sample_input ={
        'Dollars': [1000,12000, 300, 20138]
    }
    prediction = predict_freight_cost(sample_input)
    print(prediction)