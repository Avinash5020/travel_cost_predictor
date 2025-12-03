"""
Generate synthetic travel cost dataset for ML model training
"""
import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 1000

# Generate features
distance = np.random.uniform(5, 500, n_samples)  # Distance in km
vehicle_types = ['Car', 'Bike', 'SUV', 'Bus']
vehicle_type = np.random.choice(vehicle_types, n_samples)
fuel_price = np.random.uniform(80, 120, n_samples)  # Price per liter
mileage = np.random.uniform(10, 30, n_samples)  # km per liter
traffic = np.random.choice(['Low', 'Medium', 'High'], n_samples)
toll = np.random.uniform(0, 200, n_samples)  # Toll charges

# Calculate travel cost based on realistic formula
# Base cost = (Distance / Mileage) * Fuel Price + Toll
fuel_cost = (distance / mileage) * fuel_price

# Add vehicle type factor
vehicle_factor = {
    'Bike': 0.8,
    'Car': 1.0,
    'SUV': 1.3,
    'Bus': 1.5
}
vehicle_multiplier = np.array([vehicle_factor[v] for v in vehicle_type])

# Add traffic factor
traffic_factor = {
    'Low': 1.0,
    'Medium': 1.15,
    'High': 1.35
}
traffic_multiplier = np.array([traffic_factor[t] for t in traffic])

# Calculate final travel cost
travel_cost = (fuel_cost * vehicle_multiplier * traffic_multiplier) + toll

# Add some random noise
travel_cost += np.random.normal(0, 20, n_samples)
travel_cost = np.maximum(travel_cost, 0)  # Ensure no negative costs

# Create DataFrame
df = pd.DataFrame({
    'distance': distance,
    'vehicle_type': vehicle_type,
    'fuel_price': fuel_price,
    'mileage': mileage,
    'traffic': traffic,
    'toll': toll,
    'travel_cost': travel_cost
})

# Save to CSV
output_path = 'travel_cost_dataset.csv'
df.to_csv(output_path, index=False)
print(f"Dataset generated successfully!")
print(f"Shape: {df.shape}")
print(f"Saved to: {output_path}")
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset statistics:")
print(df.describe())
