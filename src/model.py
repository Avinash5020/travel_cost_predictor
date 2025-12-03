"""
Travel Cost Prediction Model
This module provides functions to load the trained model and make predictions
"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent.parent
MODEL_DIR = PROJECT_ROOT / 'saved_models'


class TravelCostPredictor:
    """Class to handle travel cost predictions"""
    
    def __init__(self):
        """Initialize the predictor by loading the trained model and preprocessors"""
        self.model = None
        self.scaler = None
        self.vehicle_encoder = None
        self.traffic_encoder = None
        self.feature_names = None
        self.is_loaded = False
        
    def load_model(self):
        """Load the trained model and all preprocessors"""
        try:
            self.model = joblib.load(MODEL_DIR / 'best_model.pkl')
            self.scaler = joblib.load(MODEL_DIR / 'scaler.pkl')
            self.vehicle_encoder = joblib.load(MODEL_DIR / 'vehicle_encoder.pkl')
            self.traffic_encoder = joblib.load(MODEL_DIR / 'traffic_encoder.pkl')
            self.feature_names = joblib.load(MODEL_DIR / 'feature_names.pkl')
            self.is_loaded = True
            print("✓ Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict(self, distance, vehicle_type, fuel_price, mileage, traffic, toll):
        """
        Predict travel cost based on input features
        
        Parameters:
        -----------
        distance : float
            Distance to travel in kilometers
        vehicle_type : str
            Type of vehicle ('Car', 'Bike', 'SUV', 'Bus')
        fuel_price : float
            Price per liter of fuel
        mileage : float
            Vehicle mileage (km per liter)
        traffic : str
            Traffic condition ('Low', 'Medium', 'High')
        toll : float
            Toll charges
            
        Returns:
        --------
        float : Predicted travel cost
        """
        if not self.is_loaded:
            raise Exception("Model not loaded. Call load_model() first.")
        
        try:
            # Encode categorical variables
            vehicle_encoded = self.vehicle_encoder.transform([vehicle_type])[0]
            traffic_encoded = self.traffic_encoder.transform([traffic])[0]
            
            # Create feature array in the correct order
            features = np.array([[
                distance,
                fuel_price,
                mileage,
                toll,
                vehicle_encoded,
                traffic_encoded
            ]])
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Make prediction
            prediction = self.model.predict(features_scaled)[0]
            
            return max(0, prediction)  # Ensure non-negative cost
            
        except Exception as e:
            raise Exception(f"Error making prediction: {e}")
    
    def get_vehicle_types(self):
        """Get list of valid vehicle types"""
        if not self.is_loaded:
            return ['Car', 'Bike', 'SUV', 'Bus']
        return self.vehicle_encoder.classes_.tolist()
    
    def get_traffic_levels(self):
        """Get list of valid traffic levels"""
        if not self.is_loaded:
            return ['Low', 'Medium', 'High']
        return self.traffic_encoder.classes_.tolist()


def predict_travel_cost(distance, vehicle_type, fuel_price, mileage, traffic, toll):
    """
    Convenience function to predict travel cost
    
    Parameters:
    -----------
    distance : float
        Distance to travel in kilometers
    vehicle_type : str
        Type of vehicle ('Car', 'Bike', 'SUV', 'Bus')
    fuel_price : float
        Price per liter of fuel
    mileage : float
        Vehicle mileage (km per liter)
    traffic : str
        Traffic condition ('Low', 'Medium', 'High')
    toll : float
        Toll charges
        
    Returns:
    --------
    float : Predicted travel cost
    """
    predictor = TravelCostPredictor()
    predictor.load_model()
    return predictor.predict(distance, vehicle_type, fuel_price, mileage, traffic, toll)


# Example usage
if __name__ == "__main__":
    print("="*50)
    print("Travel Cost Prediction - Testing")
    print("="*50)
    
    # Create predictor
    predictor = TravelCostPredictor()
    
    # Load model
    if predictor.load_model():
        print(f"\nAvailable vehicle types: {predictor.get_vehicle_types()}")
        print(f"Available traffic levels: {predictor.get_traffic_levels()}")
        
        # Test predictions
        test_cases = [
            {
                'distance': 100,
                'vehicle_type': 'Car',
                'fuel_price': 100,
                'mileage': 20,
                'traffic': 'Medium',
                'toll': 50
            },
            {
                'distance': 250,
                'vehicle_type': 'SUV',
                'fuel_price': 105,
                'mileage': 15,
                'traffic': 'High',
                'toll': 120
            },
            {
                'distance': 50,
                'vehicle_type': 'Bike',
                'fuel_price': 95,
                'mileage': 35,
                'traffic': 'Low',
                'toll': 20
            }
        ]
        
        print("\n" + "="*50)
        print("Test Predictions:")
        print("="*50)
        
        for i, test in enumerate(test_cases, 1):
            cost = predictor.predict(**test)
            print(f"\nTest Case {i}:")
            print(f"  Distance: {test['distance']} km")
            print(f"  Vehicle: {test['vehicle_type']}")
            print(f"  Fuel Price: ₹{test['fuel_price']}/L")
            print(f"  Mileage: {test['mileage']} km/L")
            print(f"  Traffic: {test['traffic']}")
            print(f"  Toll: ₹{test['toll']}")
            print(f"  → Predicted Cost: ₹{cost:.2f}")
    else:
        print("\n❌ Failed to load model. Make sure to run the training notebook first!")
