# 📖 Usage Guide - Network Forecasting

This comprehensive guide will help you use the Network Traffic Forecasting system effectively.

---

## 🎯 Table of Contents

1. [Environment Setup](#environment-setup)
2. [Data Preparation](#data-preparation)
3. [Training Models](#training-models)
4. [Making Predictions](#making-predictions)
5. [Model Evaluation](#model-evaluation)
6. [Visualization](#visualization)
7. [Troubleshooting](#troubleshooting)

---

## 🔧 Environment Setup

### Step 1: Install Python and Dependencies

```bash
# Check Python version (3.8+ required)
python --version

# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows

# Install required packages
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Step 2: Verify Installation

```python
# test_installation.py
import tensorflow as tf
import pandas as pd
import numpy as np

print(f"TensorFlow version: {tf.__version__}")
print(f"Pandas version: {pd.__version__}")
print(f"NumPy version: {np.__version__}")
print("✅ All packages installed successfully!")
```

---

## 📊 Data Preparation

### Understanding the Data Format

Each CSV file contains time-series data for a specific metric:

```csv
timestamp,value_1,value_2,...,value_n
2024-01-01 00:00:00,45.2,46.3,...,48.5
2024-01-01 01:00:00,46.3,47.1,...,49.2
```

### Loading and Preprocessing

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess(train_file, test_file):
    # Load data
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    # Extract features and targets
    X_train = train_df.iloc[:, :-1].values
    y_train = train_df.iloc[:, -1].values
    X_test = test_df.iloc[:, :-1].values
    y_test = test_df.iloc[:, -1].values
    
    # Normalize
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))
    
    # Reshape for LSTM [samples, timesteps, features]
    X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)
    X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)
    
    return (X_train_reshaped, y_train_scaled, 
            X_test_reshaped, y_test_scaled, 
            scaler_X, scaler_y)

# Example usage
X_train, y_train, X_test, y_test, scaler_X, scaler_y = load_and_preprocess(
    'B_train.csv', 'B_test.csv'
)
```

---

## 🧠 Training Models

### Model 1: LSTM

```python
from tensorflow import keras
from tensorflow.keras import layers, callbacks

def build_lstm_model(input_shape):
    model = keras.Sequential([
        layers.LSTM(128, return_sequences=True, input_shape=input_shape),
        layers.Dropout(0.2),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    return model

# Build and train
model = build_lstm_model((X_train.shape[1], X_train.shape[2]))

# Define callbacks
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7
)

# Train
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Save model
model.save('models/bandwidth_lstm.h5')
```

### Model 2: GRU

```python
def build_gru_model(input_shape):
    model = keras.Sequential([
        layers.GRU(128, return_sequences=True, input_shape=input_shape),
        layers.Dropout(0.2),
        layers.GRU(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
```

### Model 3: CNN-LSTM Hybrid

```python
def build_cnn_lstm_model(input_shape):
    model = keras.Sequential([
        layers.Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape),
        layers.MaxPooling1D(pool_size=2),
        layers.LSTM(100, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(50),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
```

### Model 4: Bidirectional LSTM

```python
def build_bidirectional_lstm(input_shape):
    model = keras.Sequential([
        layers.Bidirectional(
            layers.LSTM(128, return_sequences=True),
            input_shape=input_shape
        ),
        layers.Dropout(0.2),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
```

---

## 🔮 Making Predictions

### Single Prediction

```python
# Load trained model
model = keras.models.load_model('models/bandwidth_lstm.h5')

# Prepare input data (must match training format)
input_data = np.array([[45.2, 46.3, 47.1, 48.5]])  # Last n timesteps
input_scaled = scaler_X.transform(input_data)
input_reshaped = input_scaled.reshape(1, input_scaled.shape[1], 1)

# Predict
prediction_scaled = model.predict(input_reshaped)

# Inverse transform to original scale
prediction = scaler_y.inverse_transform(prediction_scaled)

print(f"Predicted value: {prediction[0][0]:.2f}")
```

### Batch Predictions

```python
# Predict on entire test set
predictions_scaled = model.predict(X_test)

# Inverse transform
predictions = scaler_y.inverse_transform(predictions_scaled)
actuals = scaler_y.inverse_transform(y_test)

# Display results
results_df = pd.DataFrame({
    'Actual': actuals.flatten(),
    'Predicted': predictions.flatten(),
    'Error': np.abs(actuals.flatten() - predictions.flatten())
})

print(results_df.head(10))
```

### Multi-Step Forecasting

```python
def forecast_multi_step(model, initial_data, steps, scaler_X, scaler_y):
    """Forecast multiple steps ahead"""
    predictions = []
    current_input = initial_data.copy()
    
    for _ in range(steps):
        # Predict next value
        pred_scaled = model.predict(current_input)
        pred = scaler_y.inverse_transform(pred_scaled)
        predictions.append(pred[0][0])
        
        # Update input (slide window)
        # Remove first value, append prediction
        new_input = np.roll(current_input, -1, axis=1)
        new_input[0, -1, 0] = pred_scaled[0][0]
        current_input = new_input
    
    return np.array(predictions)

# Example: Forecast next 24 hours
forecast = forecast_multi_step(model, input_reshaped, 24, scaler_X, scaler_y)
```

---

## 📊 Model Evaluation

### Calculate Metrics

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def evaluate_model(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    print(f"Performance Metrics:")
    print(f"  MSE:  {mse:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    print(f"  MAE:  {mae:.6f}")
    print(f"  R²:   {r2:.6f}")
    print(f"  MAPE: {mape:.2f}%")
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2, 'MAPE': mape}

# Evaluate
metrics = evaluate_model(actuals, predictions)
```

### Compare Multiple Models

```python
import pandas as pd

def compare_models(models_dict, X_test, y_test, scaler_y):
    results = {}
    
    for name, model_path in models_dict.items():
        model = keras.models.load_model(model_path)
        predictions_scaled = model.predict(X_test)
        predictions = scaler_y.inverse_transform(predictions_scaled)
        actuals = scaler_y.inverse_transform(y_test)
        
        metrics = evaluate_model(actuals, predictions)
        results[name] = metrics
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results).T
    print("\n📊 Model Comparison:")
    print(comparison_df.to_string())
    
    return comparison_df

# Example
models = {
    'LSTM': 'models/bandwidth_lstm.h5',
    'GRU': 'models/bandwidth_gru.h5',
    'CNN-LSTM': 'models/bandwidth_cnn_lstm.h5',
    'Bi-LSTM': 'models/bandwidth_bilstm.h5'
}

comparison = compare_models(models, X_test, y_test, scaler_y)
```

---

## 📈 Visualization

### Plot Training History

```python
import matplotlib.pyplot as plt

def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Loss During Training')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MSE)')
    ax1.legend()
    ax1.grid(True)
    
    # MAE
    ax2.plot(history.history['mae'], label='Training MAE')
    ax2.plot(history.history['val_mae'], label='Validation MAE')
    ax2.set_title('Model MAE During Training')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_training_history(history)
```

### Plot Predictions vs Actuals

```python
def plot_predictions(actuals, predictions, title='Predictions vs Actuals'):
    plt.figure(figsize=(15, 6))
    
    # Plot first 100 samples for clarity
    n = min(100, len(actuals))
    x = np.arange(n)
    
    plt.plot(x, actuals[:n], label='Actual', marker='o', markersize=4, alpha=0.7)
    plt.plot(x, predictions[:n], label='Predicted', marker='x', markersize=4, alpha=0.7)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Time Step')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('predictions_vs_actuals.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_predictions(actuals.flatten(), predictions.flatten())
```

### Residual Analysis

```python
def plot_residuals(actuals, predictions):
    residuals = actuals - predictions
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Residuals over time
    axes[0, 0].plot(residuals, alpha=0.6)
    axes[0, 0].axhline(y=0, color='r', linestyle='--')
    axes[0, 0].set_title('Residuals Over Time')
    axes[0, 0].set_xlabel('Sample')
    axes[0, 0].set_ylabel('Residual')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Residuals histogram
    axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[0, 1].set_title('Residuals Distribution')
    axes[0, 1].set_xlabel('Residual Value')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals.flatten(), dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Residuals vs predictions
    axes[1, 1].scatter(predictions, residuals, alpha=0.5)
    axes[1, 1].axhline(y=0, color='r', linestyle='--')
    axes[1, 1].set_title('Residuals vs Predictions')
    axes[1, 1].set_xlabel('Predicted Value')
    axes[1, 1].set_ylabel('Residual')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('residual_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

plot_residuals(actuals, predictions)
```

---

## 🐛 Troubleshooting

### Common Issues and Solutions

**1. Shape Mismatch Error**

```python
# Error: Input shape doesn't match expected shape
# Solution: Ensure data is reshaped correctly
X = X.reshape(samples, timesteps, features)
```

**2. Memory Error**

```python
# Error: Out of memory during training
# Solution: Reduce batch size or use gradient accumulation
model.fit(X, y, batch_size=16)  # Instead of 32
```

**3. Poor Model Performance**

```python
# Try these solutions:
# 1. Increase model capacity
# 2. Add more training epochs
# 3. Tune hyperparameters
# 4. Check data preprocessing
# 5. Add regularization (dropout, L2)
```

**4. Overfitting**

```python
# Solutions:
# 1. Add more dropout layers
# 2. Use early stopping
# 3. Reduce model complexity
# 4. Add more training data
# 5. Use data augmentation
```

---

## 💡 Best Practices

1. **Always normalize your data** before training
2. **Save scalers** along with models for inference
3. **Use early stopping** to prevent overfitting
4. **Monitor both training and validation metrics**
5. **Test on unseen data** from different time periods
6. **Version control your models** and experiments
7. **Document hyperparameters** and results

---

## 📞 Getting Help

If you encounter issues:

1. Check this usage guide thoroughly
2. Review the main README.md
3. Inspect the Jupyter notebook examples
4. Open an issue on GitHub
5. Contact the maintainers

---

<div align="center">

**Happy Forecasting! 📊🚀**

[← Back to README](./README.md)

</div>
