# 🚗 Travel Cost Prediction ML Project

A complete Machine Learning project that predicts travel costs based on distance, vehicle type, fuel price, mileage, traffic conditions, and toll charges.

## 📋 Project Overview

This project uses machine learning algorithms to predict travel costs accurately. It includes:
- Synthetic dataset generation
- Multiple ML model training and comparison
- Interactive web application using Streamlit
- Complete model deployment pipeline

## 🎯 Features

- **Multi-Model Training**: Compares Linear Regression, Decision Tree, Random Forest, and Gradient Boosting
- **Interactive UI**: Beautiful Streamlit web interface for easy predictions
- **Cost Breakdown**: Detailed analysis of fuel costs, tolls, and other factors
- **Real-time Predictions**: Instant travel cost estimates based on input parameters

## 📁 Project Structure

```
travel_cost_prediction/
│
├── data/
│   ├── generate_dataset.py      # Script to generate synthetic dataset
│   └── travel_cost_dataset.csv  # Generated dataset (after running script)
│
├── notebooks/
│   └── model_training.ipynb     # Jupyter notebook for model training
│
├── src/
│   └── model.py                 # Model loading and prediction functions
│
├── app/
│   └── streamlit_app.py         # Streamlit web application
│
├── saved_models/
│   ├── best_model.pkl           # Trained ML model (after training)
│   ├── scaler.pkl               # Feature scaler
│   ├── vehicle_encoder.pkl      # Vehicle type encoder
│   ├── traffic_encoder.pkl      # Traffic level encoder
│   └── feature_names.pkl        # Feature names
│
└── README.md                    # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd travel_cost_prediction
   ```

2. **Install required packages**
   ```bash
   pip install numpy pandas scikit-learn matplotlib seaborn joblib streamlit
   ```

### Usage

#### Step 1: Generate Dataset

```bash
cd data
python generate_dataset.py
```

This will create `travel_cost_dataset.csv` with 1000 samples.

#### Step 2: Train the Model

Open and run the Jupyter notebook:
```bash
jupyter notebook notebooks/model_training.ipynb
```

Or use VS Code to open and run all cells in the notebook.

The notebook will:
- Load and explore the dataset
- Preprocess the data
- Train 4 different ML models
- Compare their performance
- Save the best model

#### Step 3: Run the Web Application

Navigate to the project root directory first:
```bash
cd travel_cost_prediction
```

Then run the Streamlit app:
```bash
# If using virtual environment (recommended):
python -m streamlit run app/streamlit_app.py

# Or if streamlit is in your PATH:
streamlit run app/streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

#### Step 4: Test the Prediction Script (Optional)

```bash
python src/model.py
```

This will run test predictions and display results in the console.

## 💡 How to Use the Web App

1. **Adjust Trip Details**:
   - Set the distance using the slider
   - Select your vehicle type
   - Choose traffic conditions

2. **Set Fuel & Costs**:
   - Enter current fuel price
   - Input your vehicle's mileage
   - Add expected toll charges

3. **Get Prediction**:
   - Click "Predict Travel Cost"
   - View predicted cost with breakdown
   - See cost per kilometer analysis

## 📊 Model Performance

The project trains and compares 4 ML models:

| Model | Description |
|-------|-------------|
| Linear Regression | Simple baseline model |
| Decision Tree | Non-linear relationships |
| Random Forest | Ensemble of decision trees |
| Gradient Boosting | Advanced boosting algorithm |

The best performing model (typically Random Forest or Gradient Boosting) is automatically selected and saved.

## 🔧 Model Features

The model uses the following input features:

1. **Distance** (km): Total distance to travel
2. **Vehicle Type**: Car, Bike, SUV, or Bus
3. **Fuel Price** (₹/L): Current fuel price per liter
4. **Mileage** (km/L): Vehicle fuel efficiency
5. **Traffic**: Low, Medium, or High
6. **Toll** (₹): Expected toll charges

## 📈 Dataset Information

The synthetic dataset includes:
- **1000 samples**
- **7 features** (6 input + 1 target)
- **Realistic cost calculations** based on:
  - Fuel consumption
  - Vehicle efficiency factors
  - Traffic multipliers
  - Toll charges

## 🛠️ Technologies Used

- **Python 3.13+**
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation
- **Scikit-learn**: Machine learning models
- **Matplotlib & Seaborn**: Data visualization
- **Joblib**: Model serialization
- **Streamlit**: Web application framework

## 📝 Future Enhancements

- [ ] Add more vehicle types (Electric, Hybrid)
- [ ] Include weather conditions
- [ ] Add historical price trends
- [ ] Implement user authentication
- [ ] Save and compare past predictions
- [ ] Mobile-responsive design improvements
- [ ] API endpoint for external integrations
- [ ] Real-time fuel price integration

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📄 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

Created as a demonstration of end-to-end ML project development.

## 📞 Support

For issues or questions:
1. Check the troubleshooting section below
2. Review the code documentation
3. Open an issue in the project repository

## 🔍 Troubleshooting

### Model Not Loading
- Ensure you've run the training notebook completely
- Check that all files exist in `saved_models/` directory

### Streamlit App Issues
- Verify all packages are installed: `pip list`
- Check Python version: `python --version`
- Try running in a virtual environment

### Dataset Generation Fails
- Ensure NumPy and Pandas are installed
- Check write permissions in the `data/` directory

## 📚 Additional Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/)

---

**Built with ❤️ using Machine Learning and Python**
