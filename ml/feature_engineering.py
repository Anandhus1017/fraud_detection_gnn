"""
Feature engineering pipeline for fraud detection.
Extracts behavioral, temporal, and network features.
"""
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import defaultdict


class FeatureEngineer:
    """Extracts features from transaction data for fraud detection."""
    
    def __init__(self, velocity_window_hours: int = 24):
        self.velocity_window_hours = velocity_window_hours
        self.user_transaction_history = defaultdict(list)
        self.merchant_transaction_history = defaultdict(list)
        self.device_transaction_history = defaultdict(list)
        
    def extract_transaction_features(self, transaction: Dict, 
                                    historical_data: Optional[Dict] = None) -> np.ndarray:
        """
        Extract comprehensive features for a single transaction.
        
        Returns feature vector with dimensions:
        - Transaction features (10)
        - Velocity features (12)
        - Behavioral features (8)
        - Network features (5)
        """
        features = []
        
        # Transaction features
        features.extend(self._transaction_features(transaction))
        
        # Velocity features
        if historical_data:
            features.extend(self._velocity_features(transaction, historical_data))
        else:
            features.extend([0.0] * 12)  # Default zeros
        
        # Behavioral features
        if historical_data:
            features.extend(self._behavioral_features(transaction, historical_data))
        else:
            features.extend([0.0] * 8)
        
        # Network features
        if historical_data:
            features.extend(self._network_features(transaction, historical_data))
        else:
            features.extend([0.0] * 5)
        
        return np.array(features, dtype=np.float32)
    
    def _transaction_features(self, txn: Dict) -> List[float]:
        """Extract basic transaction features."""
        amount = txn.get('amount', 0)
        timestamp = txn.get('timestamp', datetime.now())
        
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        
        return [
            np.log1p(amount),  # Log-transformed amount
            amount,
            1.0 if amount > 1000 else 0.0,  # High amount flag
            1.0 if amount < 10 else 0.0,  # Low amount flag (card testing)
            self._is_round_amount(amount),
            self._hour_of_day(timestamp),
            self._day_of_week(timestamp),
            1.0 if self._is_weekend(timestamp) else 0.0,
            1.0 if self._is_night_time(timestamp) else 0.0,
            1.0 if txn.get('ip_country') != txn.get('billing_country') else 0.0,
        ]
    
    def _velocity_features(self, txn: Dict, historical: Dict) -> List[float]:
        """
        Velocity features - transaction patterns in time windows.
        Critical for detecting fraud bursts.
        """
        user_id = txn.get('user_id')
        timestamp = txn.get('timestamp')
        amount = txn.get('amount', 0)
        
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        
        # Get recent transactions for this user
        user_txns = historical.get('user_transactions', {}).get(user_id, [])
        
        # Filter to window
        window_start = timestamp - timedelta(hours=self.velocity_window_hours)
        recent_txns = [t for t in user_txns if t['timestamp'] > window_start]
        
        # Count-based velocity
        txn_count_1h = len([t for t in recent_txns if t['timestamp'] > timestamp - timedelta(hours=1)])
        txn_count_6h = len([t for t in recent_txns if t['timestamp'] > timestamp - timedelta(hours=6)])
        txn_count_24h = len(recent_txns)
        
        # Amount-based velocity
        amount_1h = sum(t['amount'] for t in recent_txns if t['timestamp'] > timestamp - timedelta(hours=1))
        amount_24h = sum(t['amount'] for t in recent_txns)
        
        # Statistical features
        avg_amount = np.mean([t['amount'] for t in recent_txns]) if recent_txns else 0
        std_amount = np.std([t['amount'] for t in recent_txns]) if len(recent_txns) > 1 else 0
        
        # Deviation from user's normal behavior
        amount_deviation = abs(amount - avg_amount) / (std_amount + 1e-6) if avg_amount > 0 else 0
        
        return [
            txn_count_1h / 10.0,  # Normalized
            txn_count_6h / 50.0,
            txn_count_24h / 100.0,
            np.log1p(amount_1h) / 10.0,
            np.log1p(amount_24h) / 10.0,
            avg_amount / 1000.0,
            std_amount / 1000.0,
            min(amount_deviation, 10.0) / 10.0,  # Clip and normalize
            1.0 if txn_count_1h > 3 else 0.0,  # Burst flag
            1.0 if txn_count_6h > 10 else 0.0,
            1.0 if amount_1h > 5000 else 0.0,
            1.0 if amount > avg_amount * 3 else 0.0,  # Unusual amount
        ]
    
    def _behavioral_features(self, txn: Dict, historical: Dict) -> List[float]:
        """User behavioral patterns."""
        user_id = txn.get('user_id')
        merchant_id = txn.get('merchant_id')
        device_id = txn.get('device_id')
        
        user_data = historical.get('users', {}).get(user_id, {})
        merchant_data = historical.get('merchants', {}).get(merchant_id, {})
        device_data = historical.get('devices', {}).get(device_id, {})
        
        # User history
        account_age_days = user_data.get('account_age_days', 0)
        user_total_txns = user_data.get('total_transactions', 0)
        user_fraud_rate = user_data.get('fraud_count', 0) / max(user_total_txns, 1)
        
        # First-time interactions (high risk)
        is_new_merchant = merchant_id not in historical.get('user_merchants', {}).get(user_id, [])
        is_new_device = device_id not in historical.get('user_devices', {}).get(user_id, [])
        
        return [
            min(account_age_days / 365.0, 1.0),  # Normalized account age
            min(user_total_txns / 1000.0, 1.0),
            user_fraud_rate,
            user_data.get('risk_score', 0.0),
            1.0 if is_new_merchant else 0.0,
            1.0 if is_new_device else 0.0,
            merchant_data.get('fraud_rate', 0.0),
            device_data.get('risk_score', 0.0),
        ]
    
    def _network_features(self, txn: Dict, historical: Dict) -> List[float]:
        """Network connectivity features (simplified for online inference)."""
        user_id = txn.get('user_id')
        device_id = txn.get('device_id')
        payment_id = txn.get('payment_method_id')
        
        # Count unique entities connected to this user
        user_devices = len(historical.get('user_devices', {}).get(user_id, []))
        user_merchants = len(historical.get('user_merchants', {}).get(user_id, []))
        user_payment_methods = len(historical.get('user_payment_methods', {}).get(user_id, []))
        
        # Device shared by multiple users (potential fraud ring)
        device_users = len(historical.get('device_users', {}).get(device_id, []))
        
        return [
            min(user_devices / 10.0, 1.0),
            min(user_merchants / 50.0, 1.0),
            min(user_payment_methods / 5.0, 1.0),
            min(device_users / 10.0, 1.0),  # Shared device indicator
            1.0 if device_users > 5 else 0.0,  # High sharing flag
        ]
    
    # Helper functions
    def _is_round_amount(self, amount: float) -> float:
        """Check if amount is round (e.g., 100, 500) - common in fraud."""
        return 1.0 if amount % 100 == 0 or amount % 50 == 0 else 0.0
    
    def _hour_of_day(self, timestamp: datetime) -> float:
        """Hour of day normalized to [0, 1]."""
        return timestamp.hour / 24.0
    
    def _day_of_week(self, timestamp: datetime) -> float:
        """Day of week normalized to [0, 1]."""
        return timestamp.weekday() / 7.0
    
    def _is_weekend(self, timestamp: datetime) -> bool:
        """Check if weekend."""
        return timestamp.weekday() >= 5
    
    def _is_night_time(self, timestamp: datetime) -> bool:
        """Check if night time (11 PM - 6 AM)."""
        hour = timestamp.hour
        return hour >= 23 or hour < 6
