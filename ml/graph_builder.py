"""
Graph builder for creating transaction graphs from relational data.
Constructs heterogeneous graphs with multiple node and edge types.
"""
import torch
import networkx as nx
from torch_geometric.data import HeteroData
from typing import Dict, List, Tuple
import numpy as np
from datetime import datetime, timedelta


class TransactionGraphBuilder:
    """Builds heterogeneous graphs from transaction data."""
    
    def __init__(self):
        self.node_mappings = {}
        
    def build_graph(self, transactions: List[Dict], 
                   users: Dict, 
                   merchants: Dict,
                   devices: Dict,
                   payment_methods: Dict,
                   temporal_window_hours: int = 24) -> HeteroData:
        """
        Build heterogeneous graph from transaction data.
        
        Args:
            transactions: List of transaction dictionaries
            users: User data dictionary
            merchants: Merchant data dictionary
            devices: Device data dictionary
            payment_methods: Payment method data dictionary
            temporal_window_hours: Time window for edges
            
        Returns:
            HeteroData graph object
        """
        data = HeteroData()
        
        # Create node mappings
        user_ids = list(set(t['user_id'] for t in transactions))
        merchant_ids = list(set(t['merchant_id'] for t in transactions))
        device_ids = list(set(t['device_id'] for t in transactions))
        payment_ids = list(set(t['payment_method_id'] for t in transactions))
        
        self.node_mappings = {
            'user': {uid: idx for idx, uid in enumerate(user_ids)},
            'merchant': {mid: idx for idx, mid in enumerate(merchant_ids)},
            'device': {did: idx for idx, did in enumerate(device_ids)},
            'payment_method': {pid: idx for idx, pid in enumerate(payment_ids)},
            'transaction': {t['transaction_id']: idx for idx, t in enumerate(transactions)}
        }
        
        # Build node features
        data['user'].x = self._build_user_features(user_ids, users)
        data['merchant'].x = self._build_merchant_features(merchant_ids, merchants)
        data['device'].x = self._build_device_features(device_ids, devices)
        data['payment_method'].x = self._build_payment_features(payment_ids, payment_methods)
        data['transaction'].x = self._build_transaction_features(transactions)
        
        # Build edges (relationships)
        data = self._build_edges(data, transactions, temporal_window_hours)
        
        # Add labels (for training)
        if any('is_fraud' in t for t in transactions):
            data['transaction'].y = torch.tensor(
                [t.get('is_fraud', 0) for t in transactions], 
                dtype=torch.float
            )
        
        return data
    
    def _build_user_features(self, user_ids: List[str], users: Dict) -> torch.Tensor:
        """Build user node features."""
        features = []
        for uid in user_ids:
            user = users.get(uid, {})
            features.append([
                user.get('account_age_days', 0) / 365.0,  # Normalized account age
                user.get('total_transactions', 0) / 1000.0,  # Normalized
                user.get('total_amount', 0) / 10000.0,
                user.get('risk_score', 0.0),
                user.get('fraud_count', 0) / 10.0,
                1.0 if user.get('country') == 'US' else 0.0,  # US flag
            ])
        return torch.tensor(features, dtype=torch.float)
    
    def _build_merchant_features(self, merchant_ids: List[str], merchants: Dict) -> torch.Tensor:
        """Build merchant node features."""
        features = []
        for mid in merchant_ids:
            merchant = merchants.get(mid, {})
            features.append([
                merchant.get('total_transactions', 0) / 10000.0,
                merchant.get('fraud_rate', 0.0),
                merchant.get('risk_score', 0.0),
                self._category_encoding(merchant.get('category', 'other')),
            ])
        return torch.tensor(features, dtype=torch.float)
    
    def _build_device_features(self, device_ids: List[str], devices: Dict) -> torch.Tensor:
        """Build device node features."""
        features = []
        for did in device_ids:
            device = devices.get(did, {})
            features.append([
                device.get('age_days', 0) / 365.0,
                device.get('risk_score', 0.0),
                1.0 if device.get('device_type') == 'mobile' else 0.0,
                device.get('transaction_count', 0) / 100.0,
            ])
        return torch.tensor(features, dtype=torch.float)
    
    def _build_payment_features(self, payment_ids: List[str], payment_methods: Dict) -> torch.Tensor:
        """Build payment method node features."""
        features = []
        for pid in payment_ids:
            pm = payment_methods.get(pid, {})
            features.append([
                pm.get('risk_score', 0.0),
                1.0 if pm.get('method_type') == 'credit_card' else 0.0,
                pm.get('transaction_count', 0) / 100.0,
            ])
        return torch.tensor(features, dtype=torch.float)
    
    def _build_transaction_features(self, transactions: List[Dict]) -> torch.Tensor:
        """Build transaction node features."""
        features = []
        for txn in transactions:
            features.append([
                np.log1p(txn.get('amount', 0)) / 10.0,  # Log-normalized amount
                self._time_of_day_encoding(txn.get('timestamp')),
                self._day_of_week_encoding(txn.get('timestamp')),
                1.0 if txn.get('ip_country') != txn.get('billing_country') else 0.0,
            ])
        return torch.tensor(features, dtype=torch.float)
    
    def _build_edges(self, data: HeteroData, transactions: List[Dict], 
                     temporal_window_hours: int) -> HeteroData:
        """Build all edge types in the graph."""
        
        # User -> Transaction edges
        user_txn_edges = [
            (self.node_mappings['user'][t['user_id']], 
             self.node_mappings['transaction'][t['transaction_id']])
            for t in transactions
        ]
        data['user', 'makes', 'transaction'].edge_index = torch.tensor(
            user_txn_edges, dtype=torch.long
        ).t().contiguous()
        
        # Transaction -> Merchant edges
        txn_merchant_edges = [
            (self.node_mappings['transaction'][t['transaction_id']], 
             self.node_mappings['merchant'][t['merchant_id']])
            for t in transactions
        ]
        data['transaction', 'at', 'merchant'].edge_index = torch.tensor(
            txn_merchant_edges, dtype=torch.long
        ).t().contiguous()
        
        # Transaction -> Device edges
        txn_device_edges = [
            (self.node_mappings['transaction'][t['transaction_id']], 
             self.node_mappings['device'][t['device_id']])
            for t in transactions
        ]
        data['transaction', 'on', 'device'].edge_index = torch.tensor(
            txn_device_edges, dtype=torch.long
        ).t().contiguous()
        
        # Transaction -> Payment Method edges
        txn_payment_edges = [
            (self.node_mappings['transaction'][t['transaction_id']], 
             self.node_mappings['payment_method'][t['payment_method_id']])
            for t in transactions
        ]
        data['transaction', 'uses', 'payment_method'].edge_index = torch.tensor(
            txn_payment_edges, dtype=torch.long
        ).t().contiguous()
        
        # Reverse edges (for message passing)
        data['transaction', 'rev_makes', 'user'].edge_index = data['user', 'makes', 'transaction'].edge_index.flip([0])
        data['merchant', 'rev_at', 'transaction'].edge_index = data['transaction', 'at', 'merchant'].edge_index.flip([0])
        data['device', 'rev_on', 'transaction'].edge_index = data['transaction', 'on', 'device'].edge_index.flip([0])
        data['payment_method', 'rev_uses', 'transaction'].edge_index = data['transaction', 'uses', 'payment_method'].edge_index.flip([0])
        
        return data
    
    def _category_encoding(self, category: str) -> float:
        """Simple category risk encoding."""
        high_risk = ['gambling', 'crypto', 'jewelry', 'electronics']
        return 1.0 if category.lower() in high_risk else 0.5
    
    def _time_of_day_encoding(self, timestamp) -> float:
        """Encode time of day (0-1, cyclical)."""
        if timestamp is None:
            return 0.5
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        hour = timestamp.hour
        return np.sin(2 * np.pi * hour / 24)
    
    def _day_of_week_encoding(self, timestamp) -> float:
        """Encode day of week (0-1, cyclical)."""
        if timestamp is None:
            return 0.5
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        day = timestamp.weekday()
        return np.sin(2 * np.pi * day / 7)
