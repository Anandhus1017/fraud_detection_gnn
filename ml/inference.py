"""
GNN Inference engine for real-time fraud scoring.
Loads trained model and provides fast prediction interface.
"""
import torch
import json
from typing import Dict, Optional
from pathlib import Path
import logging

from ml.gnn_model import FraudDetectionGNN, EnsembleModel, create_metadata
from ml.graph_builder import TransactionGraphBuilder
from ml.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


class GNNInferenceEngine:
    """
    Real-time inference engine for GNN fraud detection.
    Optimized for low-latency predictions.
    """
    
    def __init__(self, model_path: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.model = None
        self.metadata = None
        self.graph_builder = TransactionGraphBuilder()
        self.feature_engineer = FeatureEngineer()
        
        self.load_model()
        
    def load_model(self):
        """Load trained GNN model."""
        try:
            logger.info(f"Loading model from {self.model_path}")
            
            # Load metadata
            metadata_path = self.model_path.replace('.pt', '_metadata.json')
            with open(metadata_path, 'r') as f:
                metadata_dict = json.load(f)
            
            # For now, create dummy metadata (in production, save/load properly)
            # This would be loaded from the actual trained model
            dummy_graph = self._create_dummy_graph()
            self.metadata = dummy_graph.metadata()
            
            # Load model
            ensemble_model = EnsembleModel.load(self.model_path, self.metadata)
            self.model = ensemble_model.gnn_model.to(self.device)
            self.model.eval()
            
            logger.info("Model loaded successfully")
            logger.info(f"Model version: {metadata_dict.get('model_version')}")
            logger.info(f"Trained at: {metadata_dict.get('trained_at')}")
            
        except FileNotFoundError:
            logger.warning(f"Model not found at {self.model_path}. Inference will use fallback.")
            self.model = None
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.model = None
    
    def predict(self, transaction: Dict, historical: Optional[Dict] = None) -> float:
        """
        Predict fraud score for a transaction.
        
        Args:
            transaction: Transaction dictionary
            historical: Historical data for feature engineering
            
        Returns:
            Fraud score (0-1)
        """
        if self.model is None:
            logger.warning("Model not loaded, returning default score")
            return 0.5
        
        try:
            # Build mini-graph for this transaction
            # In production, this would be optimized with incremental graph updates
            graph = self._build_transaction_graph(transaction, historical)
            
            # Move to device
            graph = graph.to(self.device)
            
            # Inference
            with torch.no_grad():
                fraud_scores, _ = self.model(graph.x_dict, graph.edge_index_dict)
                
                # Get score for the transaction node (last one added)
                score = fraud_scores[-1].item()
            
            return max(0.0, min(1.0, score))  # Clamp to [0, 1]
            
        except Exception as e:
            logger.error(f"Error in GNN inference: {e}", exc_info=True)
            return 0.5  # Return neutral score on error
    
    def _build_transaction_graph(self, transaction: Dict, historical: Optional[Dict]) -> 'HeteroData':
        """Build graph for inference."""
        # For inference, we need a small graph with:
        # - The transaction
        # - Recent related transactions (from historical data)
        # - Connected entities
        
        if historical is None:
            historical = {}
        
        # Create minimal graph
        # In production, maintain a sliding window graph
        transactions = [transaction]
        
        # Add some recent user transactions for context
        user_txns = historical.get('user_transactions', {}).get(transaction['user_id'], [])
        transactions.extend(user_txns[:10])  # Last 10 transactions
        
        users = historical.get('users', {})
        merchants = historical.get('merchants', {})
        devices = historical.get('devices', {})
        payment_methods = {}
        
        graph = self.graph_builder.build_graph(
            transactions, users, merchants, devices, payment_methods
        )
        
        return graph
    
    def _create_dummy_graph(self):
        """Create minimal dummy graph for metadata extraction."""
        from torch_geometric.data import HeteroData
        
        data = HeteroData()
        data['user'].x = torch.randn(1, 6)
        data['merchant'].x = torch.randn(1, 4)
        data['device'].x = torch.randn(1, 4)
        data['payment_method'].x = torch.randn(1, 3)
        data['transaction'].x = torch.randn(1, 4)
        
        # Add minimal edges
        data['user', 'makes', 'transaction'].edge_index = torch.tensor([[0], [0]])
        data['transaction', 'at', 'merchant'].edge_index = torch.tensor([[0], [0]])
        data['transaction', 'on', 'device'].edge_index = torch.tensor([[0], [0]])
        data['transaction', 'uses', 'payment_method'].edge_index = torch.tensor([[0], [0]])
        
        # Reverse edges
        data['transaction', 'rev_makes', 'user'].edge_index = torch.tensor([[0], [0]])
        data['merchant', 'rev_at', 'transaction'].edge_index = torch.tensor([[0], [0]])
        data['device', 'rev_on', 'transaction'].edge_index = torch.tensor([[0], [0]])
        data['payment_method', 'rev_uses', 'transaction'].edge_index = torch.tensor([[0], [0]])
        
        return data
    
    def batch_predict(self, transactions: list, historical: Optional[Dict] = None) -> list:
        """Batch prediction for multiple transactions."""
        return [self.predict(txn, historical) for txn in transactions]
