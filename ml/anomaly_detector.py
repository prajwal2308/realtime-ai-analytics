"""
AI-Powered Anomaly Detection
Uses Isolation Forest for real-time anomaly detection and LSTM for forecasting
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Optional
from datetime import datetime
import structlog
import joblib
import os

logger = structlog.get_logger()

class LSTMForecaster(nn.Module):
    """LSTM Neural Network for time series forecasting"""
    
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2):
        super(LSTMForecaster, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out

class AnomalyDetector:
    """
    Real-time anomaly detection using Isolation Forest
    and forecasting using LSTM
    """
    
    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self.isolation_forest = None
        self.scaler = StandardScaler()
        self.lstm_model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.metric_history: dict = {}
        
    async def load_model(self):
        """Load pre-trained models or initialize new ones"""
        model_path = os.getenv("MODEL_PATH", "./ml/models")
        
        try:
            # Load Isolation Forest
            self.isolation_forest = joblib.load(f"{model_path}/isolation_forest.pkl")
            self.scaler = joblib.load(f"{model_path}/scaler.pkl")
            
            # Load LSTM
            self.lstm_model = LSTMForecaster().to(self.device)
            self.lstm_model.load_state_dict(
                torch.load(f"{model_path}/lstm_model.pth", map_location=self.device)
            )
            self.lstm_model.eval()
            
            logger.info("Models loaded successfully")
        except FileNotFoundError:
            logger.info("No pre-trained models found, initializing new ones")
            self._init_new_models()
    
    def _init_new_models(self):
        """Initialize new models"""
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100
        )
        self.lstm_model = LSTMForecaster().to(self.device)
        
    async def predict(self, name: str, value: float, timestamp: datetime) -> Tuple[bool, float]:
        """
        Predict if a data point is an anomaly
        
        Returns:
            Tuple of (is_anomaly: bool, anomaly_score: float)
        """
        # Update metric history
        if name not in self.metric_history:
            self.metric_history[name] = []
        
        self.metric_history[name].append({
            "value": value,
            "timestamp": timestamp
        })
        
        # Keep only last 1000 points for memory efficiency
        if len(self.metric_history[name]) > 1000:
            self.metric_history[name] = self.metric_history[name][-1000:]
        
        # Need at least 10 points for detection
        if len(self.metric_history[name]) < 10:
            return False, 0.0
        
        # Prepare features
        recent_values = [p["value"] for p in self.metric_history[name][-50:]]
        features = self._extract_features(recent_values)
        
        # Scale features
        features_scaled = self.scaler.transform([features])
        
        # Predict anomaly
        anomaly_score = -self.isolation_forest.score_samples(features_scaled)[0]
        is_anomaly = self.isolation_forest.predict(features_scaled)[0] == -1
        
        # Normalize score to 0-1 range
        normalized_score = min(1.0, max(0.0, anomaly_score / 0.6))
        
        return is_anomaly, normalized_score
    
    def _extract_features(self, values: List[float]) -> List[float]:
        """Extract statistical features from time series data"""
        if len(values) < 10:
            return [0.0] * 10
        
        arr = np.array(values)
        
        features = [
            np.mean(arr),                    # Mean
            np.std(arr),                     # Standard deviation
            np.min(arr),                     # Minimum
            np.max(arr),                     # Maximum
            np.percentile(arr, 25),            # Q1
            np.percentile(arr, 50),            # Median
            np.percentile(arr, 75),            # Q3
            np.mean(arr[-5:]),               # Recent mean (last 5 points)
            np.mean(arr[-10:]) - np.mean(arr),  # Deviation from overall mean
            (arr[-1] - arr[-2]) / (arr[-2] + 1e-8) if len(arr) > 1 else 0.0  # Rate of change
        ]
        
        return features
    
    async def forecast(self, metric_name: str, historical_data: List[float], 
                       horizon: int = 24) -> List[dict]:
        """
        Forecast future values using LSTM
        
        Args:
            metric_name: Name of the metric
            historical_data: Historical values
            horizon: Number of steps to forecast
            
        Returns:
            List of prediction dictionaries with timestamp and value
        """
        if len(historical_data) < 50 or self.lstm_model is None:
            # Return simple linear prediction if not enough data
            return self._simple_forecast(historical_data, horizon)
        
        # Prepare sequence for LSTM
        seq_length = 50
        sequence = historical_data[-seq_length:]
        
        # Normalize
        mean = np.mean(sequence)
        std = np.std(sequence) + 1e-8
        normalized = [(x - mean) / std for x in sequence]
        
        predictions = []
        current_sequence = normalized.copy()
        
        with torch.no_grad():
            for i in range(horizon):
                # Prepare input
                x = torch.FloatTensor(current_sequence[-seq_length:]).unsqueeze(0).unsqueeze(-1)
                x = x.to(self.device)
                
                # Predict
                pred = self.lstm_model(x).item()
                
                # Denormalize
                actual_pred = pred * std + mean
                
                predictions.append({
                    "step": i + 1,
                    "value": float(actual_pred),
                    "confidence": max(0.5, 1.0 - (i * 0.02))  # Confidence decreases with horizon
                })
                
                # Update sequence for next prediction
                current_sequence.append(pred)
        
        return predictions
    
    def _simple_forecast(self, data: List[float], horizon: int) -> List[dict]:
        """Simple linear forecast when ML model is unavailable"""
        if len(data) < 2:
            return [{"step": i+1, "value": data[-1] if data else 0.0, "confidence": 0.5} 
                    for i in range(horizon)]
        
        # Calculate trend
        recent = data[-10:]
        trend = (recent[-1] - recent[0]) / len(recent) if len(recent) > 1 else 0
        
        last_value = data[-1]
        predictions = []
        
        for i in range(horizon):
            predicted = last_value + (trend * (i + 1))
            predictions.append({
                "step": i + 1,
                "value": float(predicted),
                "confidence": max(0.3, 0.8 - (i * 0.03))
            })
        
        return predictions
    
    async def train(self, historical_data: List[dict]):
        """Train models on historical data"""
        logger.info(f"Training models on {len(historical_data)} data points")
        
        # Group by metric name
        metrics = {}
        for point in historical_data:
            name = point.get("name", "unknown")
            if name not in metrics:
                metrics[name] = []
            metrics[name].append(point["value"])
        
        # Prepare training data for Isolation Forest
        X = []
        for name, values in metrics.items():
            if len(values) >= 20:
                features = self._extract_features(values)
                X.append(features)
        
        if len(X) > 10:
            X = np.array(X)
            X_scaled = self.scaler.fit_transform(X)
            self.isolation_forest.fit(X_scaled)
            logger.info("Isolation Forest trained")
            
            # Save models
            await self._save_models()
        
        # Train LSTM on time series data
        if any(len(v) > 100 for v in metrics.values()):
            await self._train_lstm(metrics)
    
    async def _train_lstm(self, metrics: dict):
        """Train LSTM model"""
        logger.info("Training LSTM model...")
        
        # Prepare sequences
        sequences = []
        targets = []
        seq_length = 50
        
        for name, values in metrics.items():
            if len(values) > seq_length + 1:
                for i in range(len(values) - seq_length - 1):
                    seq = values[i:i+seq_length]
                    target = values[i+seq_length]
                    sequences.append(seq)
                    targets.append(target)
        
        if len(sequences) < 100:
            logger.warning("Not enough data to train LSTM")
            return
        
        # Convert to tensors
        X = torch.FloatTensor(sequences).unsqueeze(-1)
        y = torch.FloatTensor(targets).unsqueeze(-1)
        
        # Normalize
        mean = X.mean()
        std = X.std() + 1e-8
        X = (X - mean) / std
        y = (y - mean) / std
        
        # Training
        self.lstm_model.train()
        optimizer = torch.optim.Adam(self.lstm_model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        epochs = 50
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.lstm_model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"LSTM Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
        
        self.lstm_model.eval()
        logger.info("LSTM training complete")
    
    async def _save_models(self):
        """Save trained models to disk"""
        model_path = os.getenv("MODEL_PATH", "./ml/models")
        os.makedirs(model_path, exist_ok=True)
        
        joblib.dump(self.isolation_forest, f"{model_path}/isolation_forest.pkl")
        joblib.dump(self.scaler, f"{model_path}/scaler.pkl")
        
        if self.lstm_model:
            torch.save(self.lstm_model.state_dict(), f"{model_path}/lstm_model.pth")
        
        logger.info("Models saved successfully")
