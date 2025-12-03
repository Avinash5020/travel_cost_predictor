"""
Travel Cost Prediction Web Application
Streamlit UI for predicting travel costs
"""
import streamlit as st
import sys
from pathlib import Path

# Add src directory to path
src_path = Path(__file__).parent.parent / 'src'
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from model import TravelCostPredictor  # type: ignore

# Page configuration
st.set_page_config(
    page_title="Travel Cost Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        height: 3em;
        font-size: 18px;
        font-weight: bold;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize predictor
@st.cache_resource
def load_predictor():
    """Load the ML model (cached)"""
    predictor = TravelCostPredictor()
    if predictor.load_model():
        return predictor
    return None

# Main app
def main():
    # Header
    st.title("🚗 Travel Cost Prediction System")
    st.markdown("### Predict your travel expenses using Machine Learning")
    st.markdown("---")
    
    # Load predictor
    predictor = load_predictor()
    
    if predictor is None:
        st.error("❌ Failed to load the prediction model. Please train the model first by running the Jupyter notebook.")
        st.info("📝 Run: `notebooks/model_training.ipynb` to train the model.")
        return
    
    # Sidebar - Information
    with st.sidebar:
        st.header("ℹ️ About")
        st.info(
            "This application predicts travel costs based on:\n"
            "- Distance\n"
            "- Vehicle Type\n"
            "- Fuel Price\n"
            "- Mileage\n"
            "- Traffic Conditions\n"
            "- Toll Charges"
        )
        st.markdown("---")
        st.header("📊 Model Info")
        st.success("Model Status: ✓ Loaded")
        st.write(f"**Vehicle Types:** {len(predictor.get_vehicle_types())}")
        st.write(f"**Traffic Levels:** {len(predictor.get_traffic_levels())}")
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Trip Details")
        
        # Distance input
        distance = st.slider(
            "Distance (km)",
            min_value=1,
            max_value=500,
            value=100,
            step=1,
            help="Enter the distance you plan to travel"
        )
        
        # Vehicle type
        vehicle_type = st.selectbox(
            "Vehicle Type",
            options=predictor.get_vehicle_types(),
            help="Select your vehicle type"
        )
        
        # Traffic condition
        traffic = st.selectbox(
            "Traffic Condition",
            options=predictor.get_traffic_levels(),
            help="Expected traffic during your trip"
        )
    
    with col2:
        st.subheader("⛽ Fuel & Costs")
        
        # Fuel price
        fuel_price = st.number_input(
            "Fuel Price (₹/Liter)",
            min_value=50.0,
            max_value=200.0,
            value=100.0,
            step=0.5,
            help="Current fuel price per liter"
        )
        
        # Mileage
        mileage = st.number_input(
            "Vehicle Mileage (km/L)",
            min_value=5.0,
            max_value=50.0,
            value=20.0,
            step=0.5,
            help="Your vehicle's fuel efficiency"
        )
        
        # Toll charges
        toll = st.number_input(
            "Toll Charges (₹)",
            min_value=0.0,
            max_value=500.0,
            value=50.0,
            step=10.0,
            help="Expected toll charges"
        )
    
    # Prediction button
    st.markdown("---")
    
    if st.button("🔮 Predict Travel Cost"):
        try:
            with st.spinner("Calculating travel cost..."):
                # Make prediction
                predicted_cost = predictor.predict(
                    distance=distance,
                    vehicle_type=vehicle_type,
                    fuel_price=fuel_price,
                    mileage=mileage,
                    traffic=traffic,
                    toll=toll
                )
                
                # Display result
                st.markdown(f"""
                    <div class="prediction-box">
                        <h2>Predicted Travel Cost</h2>
                        <div class="prediction-value">₹ {predicted_cost:,.2f}</div>
                        <p>This is an estimated cost based on your inputs</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Breakdown
                st.subheader("💰 Cost Breakdown")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    fuel_cost = (distance / mileage) * fuel_price
                    st.metric("Fuel Cost", f"₹{fuel_cost:,.2f}")
                
                with col2:
                    st.metric("Toll Charges", f"₹{toll:,.2f}")
                
                with col3:
                    other_cost = predicted_cost - fuel_cost - toll
                    st.metric("Other Factors", f"₹{other_cost:,.2f}")
                
                # Additional insights
                st.markdown("---")
                st.subheader("📈 Trip Summary")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Distance:** {distance} km")
                    st.write(f"**Vehicle:** {vehicle_type}")
                    st.write(f"**Traffic:** {traffic}")
                
                with col2:
                    st.write(f"**Fuel Price:** ₹{fuel_price}/L")
                    st.write(f"**Mileage:** {mileage} km/L")
                    st.write(f"**Cost per km:** ₹{predicted_cost/distance:.2f}")
                
        except Exception as e:
            st.error(f"❌ Error making prediction: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "Built with ❤️ using Streamlit and Machine Learning | "
        "© 2025 Travel Cost Predictor"
        "</p>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
