import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
 
from inferencing.predict_freight import predict_freight_cost
from inferencing.predict_invoice_flagging import predict_invoice_flag

# page configuration
st.set_page_config(
    page_title="Vendor Invoice Intelligence Portal",
    page_icon='📦',
    layout='wide'
)

# header
st.markdown("""
# Vendor Invoice Intelligence Portal
### AI Driven Freight Cost Prediction & Invoice Risk Flagging
""")

st.divider()

# sidebar
st.sidebar.title("Model Selection")
selected_model = st.sidebar.radio(
    "Choose Prediction Module",
    [
        "Freight Cost Prediction",
        "Invoice Manual Approval Flag Prediction"
    ]
)

# freight cost prediction
if selected_model=='Freight Cost Prediction':
    st.subheader("Freight Cost prediction")

    st.markdown("""
    **Objective**
        Predict freight cost for a vendor invoice using **Quantity** and **Invoice Dollars**
    """)

    with st.form('freight_form'):
        col1, col2 = st.columns(2)

        with col1:
            quantity = st.number_input(
                "Quantity",
                min_value=1.0,
                value=1200.0
            )
        with col1:
            dollars = st.number_input(
                "Invoice Dollars",
                min_value=1.0,
                value=18500.0
            )

        submit_freight = st.form_submit_button("Predict")

    if submit_freight:
        input_data ={
            'Dollars': dollars
        }

        prediction = predict_freight_cost(input_data)['Predicted_Freight'].values[0]

        st.success("Prediction completted successfully.")

        st.metric(
            label='Estimated Freight Cost',
            value=f"Estimated Freight Cost: ${prediction}"
        )

else:
    st.subheader("Invoice Manual Approval Prediction")

    st.markdown("""
    **Objective**
    Predict wether a vendor invoice should be **flagged for manual approval**
    based on abnormal cost, or delivery patterns.
    """)

    with st.form('invoice_flag_form'):
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            invoice_quantity = st.number_input(
                "Invoice Quantity",
                min_value=1.0,
                value=50.0
            )
            freight = st.number_input(
                "Invoice Freight",
                min_value=0.0,
                value=1.70
            )
        with col2:
            dollars = st.number_input(
                "Invoice Dollars",
                min_value=1.0,
                value=352.95
            )
            total_item_quantity = st.number_input(
                "Total Item Dollars",
                min_value=1.0,
                value=162.0
            )  
        with col3:
            total_item_dollars = st.number_input(
                "Total Item Dollars",
                min_value=1.0,
                value=2476.0
            )          

        submit_freight = st.form_submit_button("Evaluate Risk")

    if submit_freight:
        input_data ={
            'invoice_quantity': [invoice_quantity],
            'invoice_dollars': [dollars],
            'invoice_freight': [freight],
            'total_item_quantity': [total_item_quantity],
            'total_item_dollars': [total_item_dollars]
        }

        flag_prediction = predict_invoice_flag(input_data)['Predicted_Flag']
        is_flagged = bool(flag_prediction[0])

        st.success("Prediction completted successfully.")

        if is_flagged:
            st.error("Invoice requires **Manual Approval**")
        else:
            st.error("Invoice is **Safe for Auto-Approval**")