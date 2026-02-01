"""
Model training script for GNN fraud detection.
Trains GraphSAGE model on labeled transaction data.
"""
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
import json
import argparse
import logging
from pathlib import Path
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix
import numpy as np
from datetime import datetime

from ml.graph_builder import TransactionGraphBuilder
from ml.gnn_model import FraudDetectionGNN, create_metadata, EnsembleModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GNNTrainer:
    """Trainer for GNN fraud detection model."""
    
    def __init__(self, hidden_channels: int = 128, num_layers: int = 3, lr: float = 0.001):
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.lr = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Using device: {self.device}")
        
    def load_data(self, data_dir: str):
        """Load transaction data and build graph."""
        logger.info("Loading data...")
        
        with open(f'{data_dir}/transactions.json', 'r') as f:
            transactions = json.load(f)
        
        with open(f'{data_dir}/users.json', 'r') as f:
            users_list = json.load(f)
            users = {u['user_id']: u for u in users_list}
        
        with open(f'{data_dir}/merchants.json', 'r') as f:
            merchants_list = json.load(f)
            merchants = {m['merchant_id']: m for m in merchants_list}
        
        # Build devices and payment methods from transactions
        devices = {}
        payment_methods = {}
        
        for txn in transactions:
            device_id = txn['device_id']
            if device_id not in devices:
                devices[device_id] = {
                    'device_id': device_id,
                    'age_days': 30,
                    'risk_score': 0.1,
                    'transaction_count': 0
                }
        
        for txn in transactions:
            pm_id = txn['payment_method_id']
            if pm_id not in payment_methods:
                payment_methods[pm_id] = {
                    'payment_method_id': pm_id,
                    'risk_score': 0.1,
                    'transaction_count': 0
                }
        
        logger.info(f"Loaded {len(transactions)} transactions, {len(users)} users, {len(merchants)} merchants")
        
        # Build graph
        logger.info("Building graph...")
        graph_builder = TransactionGraphBuilder()
        graph = graph_builder.build_graph(transactions, users, merchants, devices, payment_methods)
        
        logger.info(f"Graph built: {graph}")
        
        return graph, transactions
    
    def train(self, data: HeteroData, epochs: int = 50, batch_size: int = 1024):
        """Train the GNN model."""
        logger.info("Initializing model...")
        
        # Create model
        metadata = data.metadata()
        model = FraudDetectionGNN(
            metadata=metadata,
            hidden_channels=self.hidden_channels,
            num_layers=self.num_layers
        ).to(self.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        
        # Move data to device
        data = data.to(self.device)
        
        # Split data (80/10/10 train/val/test)
        num_txns = data['transaction'].y.shape[0]
        indices = torch.randperm(num_txns)
        
        train_idx = indices[:int(0.8 * num_txns)]
        val_idx = indices[int(0.8 * num_txns):int(0.9 * num_txns)]
        test_idx = indices[int(0.9 * num_txns):]
        
        # Calculate class weights for imbalanced data
        fraud_count = data['transaction'].y.sum().item()
        legit_count = num_txns - fraud_count
        pos_weight = torch.tensor([legit_count / fraud_count]).to(self.device)
        
        logger.info(f"Training set: {len(train_idx)}, Validation: {len(val_idx)}, Test: {len(test_idx)}")
        logger.info(f"Fraud rate: {fraud_count / num_txns * 100:.2f}%")
        logger.info(f"Positive class weight: {pos_weight.item():.2f}")
        
        best_val_auc = 0
        best_model_state = None
        
        # Training loop
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            
            # Forward pass
            fraud_scores, embeddings = model(data.x_dict, data.edge_index_dict)
            
            # Loss on training set
            train_scores = fraud_scores[train_idx]
            train_labels = data['transaction'].y[train_idx]
            
            loss = F.binary_cross_entropy(train_scores, train_labels, weight=None)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_scores = fraud_scores[val_idx]
                val_labels = data['transaction'].y[val_idx]
                
                val_loss = F.binary_cross_entropy(val_scores, val_labels)
                val_auc = roc_auc_score(val_labels.cpu(), val_scores.cpu())
                
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_model_state = model.state_dict().copy()
            
            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{epochs} - "
                    f"Train Loss: {loss.item():.4f}, "
                    f"Val Loss: {val_loss.item():.4f}, "
                    f"Val AUC: {val_auc:.4f}"
                )
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        # Final evaluation on test set
        logger.info("Evaluating on test set...")
        model.eval()
        with torch.no_grad():
            fraud_scores, _ = model(data.x_dict, data.edge_index_dict)
            test_scores = fraud_scores[test_idx]
            test_labels = data['transaction'].y[test_idx]
            
            metrics = self._calculate_metrics(test_scores.cpu(), test_labels.cpu())
        
        logger.info("\n=== Test Set Performance ===")
        logger.info(f"AUC-ROC: {metrics['auc_roc']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1_score']:.4f}")
        logger.info(f"False Positive Rate: {metrics['false_positive_rate']:.4f}")
        
        return model, metadata, metrics
    
    def _calculate_metrics(self, scores: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5):
        """Calculate evaluation metrics."""
        predictions = (scores > threshold).long()
        
        auc_roc = roc_auc_score(labels.numpy(), scores.numpy())
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels.numpy(), predictions.numpy(), average='binary'
        )
        
        cm = confusion_matrix(labels.numpy(), predictions.numpy())
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn)
        
        return {
            'auc_roc': auc_roc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'false_positive_rate': fpr,
            'confusion_matrix': cm.tolist()
        }
    
    def save_model(self, model: FraudDetectionGNN, metadata, metrics: dict, output_path: str):
        """Save trained model."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        ensemble_model = EnsembleModel(model)
        ensemble_model.save(output_path)
        
        # Save metadata
        metadata_path = output_path.replace('.pt', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump({
                'model_version': 'gnn_v1.0.0',
                'trained_at': datetime.utcnow().isoformat(),
                'hidden_channels': self.hidden_channels,
                'num_layers': self.num_layers,
                'metrics': metrics
            }, f, indent=2)
        
        logger.info(f"Model saved to {output_path}")
        logger.info(f"Metadata saved to {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train GNN fraud detection model')
    parser.add_argument('--data-dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--output', type=str, default='./data/models/fraud_gnn_model.pt', help='Output model path')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--hidden-channels', type=int, default=128, help='Hidden channels')
    parser.add_argument('--num-layers', type=int, default=3, help='Number of GNN layers')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    
    args = parser.parse_args()
    
    trainer = GNNTrainer(
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        lr=args.lr
    )
    
    # Load data
    graph, transactions = trainer.load_data(args.data_dir)
    
    # Train model
    model, metadata, metrics = trainer.train(graph, epochs=args.epochs)
    
    # Save model
    trainer.save_model(model, metadata, metrics, args.output)
    
    logger.info("Training complete!")
