"""
GraphSAGE-based GNN model for fraud detection.
Implements heterogeneous graph neural network for transaction fraud scoring.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, to_hetero
from torch_geometric.data import HeteroData
from typing import Dict, Tuple


class GraphSAGE(nn.Module):
    """Base GraphSAGE model for homogeneous graphs."""
    
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, num_layers: int = 3):
        super().__init__()
        
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        
        self.convs.append(SAGEConv(hidden_channels, out_channels))
        
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.3, training=self.training)
        
        x = self.convs[-1](x, edge_index)
        return x


class FraudDetectionGNN(nn.Module):
    """
    Heterogeneous GNN for fraud detection.
    Processes transaction graphs with multiple entity types.
    """
    
    def __init__(self, metadata: Tuple, hidden_channels: int = 128, num_layers: int = 3):
        super().__init__()
        
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        
        # Node type specific encoders
        self.user_encoder = nn.Linear(6, hidden_channels)  # 6 user features
        self.merchant_encoder = nn.Linear(4, hidden_channels)  # 4 merchant features
        self.device_encoder = nn.Linear(4, hidden_channels)  # 4 device features
        self.payment_encoder = nn.Linear(3, hidden_channels)  # 3 payment features
        self.transaction_encoder = nn.Linear(4, hidden_channels)  # 4 transaction features
        
        # Base GraphSAGE (will be converted to heterogeneous)
        self.gnn = GraphSAGE(
            in_channels=hidden_channels,
            hidden_channels=hidden_channels,
            out_channels=hidden_channels,
            num_layers=num_layers
        )
        
        # Convert to heterogeneous graph
        self.gnn = to_hetero(self.gnn, metadata, aggr='mean')
        
        # Fraud prediction head (for transactions)
        self.fraud_predictor = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels // 2, 1),
            nn.Sigmoid()
        )
        
        # Attention weights for explainability
        self.attention = nn.Linear(hidden_channels, 1)
        
    def forward(self, x_dict: Dict, edge_index_dict: Dict) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass through the heterogeneous GNN.
        
        Args:
            x_dict: Dictionary of node features {node_type: tensor}
            edge_index_dict: Dictionary of edge indices {edge_type: tensor}
            
        Returns:
            fraud_scores: Tensor of fraud probabilities
            embeddings: Dictionary of node embeddings for explainability
        """
        # Encode each node type
        encoded_dict = {}
        
        if 'user' in x_dict:
            encoded_dict['user'] = F.relu(self.user_encoder(x_dict['user']))
        if 'merchant' in x_dict:
            encoded_dict['merchant'] = F.relu(self.merchant_encoder(x_dict['merchant']))
        if 'device' in x_dict:
            encoded_dict['device'] = F.relu(self.device_encoder(x_dict['device']))
        if 'payment_method' in x_dict:
            encoded_dict['payment_method'] = F.relu(self.payment_encoder(x_dict['payment_method']))
        if 'transaction' in x_dict:
            encoded_dict['transaction'] = F.relu(self.transaction_encoder(x_dict['transaction']))
        
        # Pass through heterogeneous GNN
        embeddings = self.gnn(encoded_dict, edge_index_dict)
        
        # Predict fraud for transactions
        transaction_embeddings = embeddings['transaction']
        fraud_scores = self.fraud_predictor(transaction_embeddings).squeeze(-1)
        
        return fraud_scores, embeddings
    
    def explain(self, embeddings: Dict, node_idx: int) -> Dict[str, float]:
        """
        Generate explanation for a transaction's fraud score.
        Returns attention weights for different node types.
        """
        transaction_emb = embeddings['transaction'][node_idx:node_idx+1]
        
        explanations = {}
        for node_type, emb in embeddings.items():
            if node_type == 'transaction':
                continue
            
            # Simplified attention mechanism
            similarity = F.cosine_similarity(transaction_emb, emb.mean(dim=0, keepdim=True))
            explanations[node_type] = similarity.item()
        
        return explanations


class EnsembleModel:
    """
    Simplified ensemble wrapper (actual ensemble logic in ensemble.py).
    This is for model serialization/loading.
    """
    
    def __init__(self, gnn_model: FraudDetectionGNN):
        self.gnn_model = gnn_model
        
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.gnn_model.state_dict(),
            'hidden_channels': self.gnn_model.hidden_channels,
            'num_layers': self.gnn_model.num_layers,
        }, path)
    
    @classmethod
    def load(cls, path: str, metadata: Tuple):
        """Load model checkpoint."""
        checkpoint = torch.load(path)
        
        model = FraudDetectionGNN(
            metadata=metadata,
            hidden_channels=checkpoint['hidden_channels'],
            num_layers=checkpoint['num_layers']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return cls(model)


def create_metadata(sample_data: HeteroData) -> Tuple:
    """Extract metadata from sample graph for model initialization."""
    return sample_data.metadata()
