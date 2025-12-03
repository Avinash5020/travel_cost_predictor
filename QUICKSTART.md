# Travel Cost Prediction - Quick Start Guide

## 🚀 Quick Start (3 Steps)

### 1️⃣ Generate Dataset
```bash
cd data
python generate_dataset.py
cd ..
```

### 2️⃣ Train Model
Open `notebooks/model_training.ipynb` in Jupyter or VS Code and run all cells.

### 3️⃣ Launch App
```bash
# From project root:
python -m streamlit run app/streamlit_app.py
```

## 📝 What Each File Does

- `data/generate_dataset.py` - Creates synthetic travel data
- `notebooks/model_training.ipynb` - Trains ML models
- `src/model.py` - Model loading and prediction logic
- `app/streamlit_app.py` - Web interface

## ⚡ One-Line Commands

Generate data and test model:
```bash
cd data && python generate_dataset.py && cd .. && python src/model.py
```

## 🎯 Input Parameters

- **Distance**: 1-500 km
- **Vehicle**: Car, Bike, SUV, Bus
- **Fuel Price**: ₹50-200 per liter
- **Mileage**: 5-50 km/L
- **Traffic**: Low, Medium, High
- **Toll**: ₹0-500

## 💰 Example Prediction

**Input:**
- Distance: 100 km
- Vehicle: Car
- Fuel Price: ₹100/L
- Mileage: 20 km/L
- Traffic: Medium
- Toll: ₹50

**Expected Output:** ₹600-800

## 🔧 Troubleshooting

**"Model not found"**
→ Run the training notebook first

**"Module not found"**
→ Run: `pip install -r requirements.txt`

**"Streamlit not working"**
→ Check: `streamlit --version`

## 📊 Model Accuracy

Expected R² Score: > 0.95
Expected RMSE: < 150

---
Happy Predicting! 🚗💨
