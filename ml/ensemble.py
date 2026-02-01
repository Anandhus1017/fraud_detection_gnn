"""
Ensemble logic combining Rule Engine and GNN predictions.
Core decision-making component for fraud detection.
"""
from typing import Dict, List, Tuple
import numpy as np


class FraudEnsemble:
    """
    Ensemble combining rule-based and GNN-based fraud detection.
    Provides weighted voting and explainability.
    """
    
    def __init__(self, rule_weight: float = 0.3, gnn_weight: float = 0.7, threshold: float = 0.7):
        """
        Initialize ensemble.
        
        Args:
            rule_weight: Weight for rule engine score (default 0.3)
            gnn_weight: Weight for GNN score (default 0.7)
            threshold: Fraud decision threshold (default 0.7)
        """
        assert abs(rule_weight + gnn_weight - 1.0) < 1e-6, "Weights must sum to 1.0"
        
        self.rule_weight = rule_weight
        self.gnn_weight = gnn_weight
        self.threshold = threshold
        
    def predict(self, rule_score: float, gnn_score: float, 
                triggered_rules: List[str] = None) -> Dict:
        """
        Combine rule and GNN scores to make final fraud decision.
        
        Args:
            rule_score: Score from rule engine (0-1)
            gnn_score: Score from GNN model (0-1)
            triggered_rules: List of triggered rule names
            
        Returns:
            Dictionary with decision, scores, and explanations
        """
        # Weighted ensemble
        ensemble_score = (self.rule_weight * rule_score + self.gnn_weight * gnn_score)
        
        # Special case: If rules have very high confidence, increase weight
        if rule_score > 0.9:
            ensemble_score = max(ensemble_score, 0.85)
        
        # Make decision
        decision, risk_level = self._make_decision(ensemble_score)
        
        # Generate explanation
        explanation = self._generate_explanation(
            rule_score, gnn_score, ensemble_score, triggered_rules
        )
        
        return {
            'fraud_score': float(ensemble_score),
            'rule_score': float(rule_score),
            'gnn_score': float(gnn_score),
            'decision': decision,
            'risk_level': risk_level,
            'explanation': explanation,
            'model_used': self._dominant_model(rule_score, gnn_score),
        }
    
    def _make_decision(self, score: float) -> Tuple[str, str]:
        """
        Convert score to decision and risk level.
        
        Returns:
            (decision, risk_level) tuple
        """
        if score >= self.threshold:
            decision = 'declined'
            risk_level = 'high'
        elif score >= 0.5:
            decision = 'review'
            risk_level = 'medium'
        else:
            decision = 'approved'
            risk_level = 'low'
        
        return decision, risk_level
    
    def _generate_explanation(self, rule_score: float, gnn_score: float, 
                             ensemble_score: float, triggered_rules: List[str]) -> List[str]:
        """Generate human-readable explanation of the decision."""
        explanations = []
        
        # Overall assessment
        if ensemble_score >= 0.8:
            explanations.append(f"High fraud risk detected (score: {ensemble_score:.2f})")
        elif ensemble_score >= 0.5:
            explanations.append(f"Medium fraud risk detected (score: {ensemble_score:.2f})")
        else:
            explanations.append(f"Low fraud risk (score: {ensemble_score:.2f})")
        
        # Rule engine contribution
        if rule_score > 0.5:
            explanations.append(f"Rule engine flagged transaction (score: {rule_score:.2f})")
            if triggered_rules:
                rule_summary = ', '.join(triggered_rules[:3])  # Top 3 rules
                if len(triggered_rules) > 3:
                    rule_summary += f" and {len(triggered_rules) - 3} more"
                explanations.append(f"Triggered rules: {rule_summary}")
        
        # GNN contribution
        if gnn_score > 0.5:
            explanations.append(f"GNN model detected suspicious patterns (score: {gnn_score:.2f})")
            if gnn_score > 0.8:
                explanations.append("Transaction graph shows fraud-like network behavior")
        
        # Model agreement/disagreement
        agreement = abs(rule_score - gnn_score)
        if agreement < 0.2:
            explanations.append("Both models agree on the assessment")
        elif rule_score > gnn_score + 0.3:
            explanations.append("Rule engine more suspicious than GNN model")
        elif gnn_score > rule_score + 0.3:
            explanations.append("GNN model more suspicious than rule engine")
        
        return explanations
    
    def _dominant_model(self, rule_score: float, gnn_score: float) -> str:
        """Determine which model contributed more to the decision."""
        weighted_rule = self.rule_weight * rule_score
        weighted_gnn = self.gnn_weight * gnn_score
        
        if abs(weighted_rule - weighted_gnn) < 0.1:
            return 'ensemble'
        elif weighted_rule > weighted_gnn:
            return 'rule_engine'
        else:
            return 'gnn'
    
    def calibrate_threshold(self, target_fraud_rate: float = 0.02):
        """
        Adjust threshold to achieve target fraud rate.
        This would be called during model validation.
        """
        # Simple adjustment (in production, use historical data)
        if target_fraud_rate < 0.01:
            self.threshold = 0.5
        elif target_fraud_rate < 0.05:
            self.threshold = 0.7
        else:
            self.threshold = 0.8
    
    def update_weights(self, rule_weight: float, gnn_weight: float):
        """Update ensemble weights dynamically."""
        assert abs(rule_weight + gnn_weight - 1.0) < 1e-6, "Weights must sum to 1.0"
        self.rule_weight = rule_weight
        self.gnn_weight = gnn_weight


class AdaptiveEnsemble(FraudEnsemble):
    """
    Adaptive ensemble that adjusts weights based on recent performance.
    More advanced version that learns over time.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rule_performance_history = []
        self.gnn_performance_history = []
        self.adaptation_window = 1000  # Transactions
        
    def update_performance(self, prediction: Dict, ground_truth: bool):
        """
        Update model performance tracking.
        
        Args:
            prediction: Prediction dictionary from ensemble
            ground_truth: True label (True=fraud, False=legit)
        """
        # Track individual model performance
        rule_correct = (prediction['rule_score'] > 0.5) == ground_truth
        gnn_correct = (prediction['gnn_score'] > 0.5) == ground_truth
        
        self.rule_performance_history.append(1.0 if rule_correct else 0.0)
        self.gnn_performance_history.append(1.0 if gnn_correct else 0.0)
        
        # Keep only recent history
        if len(self.rule_performance_history) > self.adaptation_window:
            self.rule_performance_history.pop(0)
            self.gnn_performance_history.pop(0)
        
        # Adapt weights if enough data
        if len(self.rule_performance_history) >= 100:
            self._adapt_weights()
    
    def _adapt_weights(self):
        """Adjust weights based on recent performance."""
        rule_acc = np.mean(self.rule_performance_history[-100:])
        gnn_acc = np.mean(self.gnn_performance_history[-100:])
        
        # Normalize to weights that sum to 1
        total = rule_acc + gnn_acc
        if total > 0:
            new_rule_weight = rule_acc / total
            new_gnn_weight = gnn_acc / total
            
            # Smooth transition (don't change too drastically)
            alpha = 0.1  # Learning rate
            self.rule_weight = (1 - alpha) * self.rule_weight + alpha * new_rule_weight
            self.gnn_weight = (1 - alpha) * self.gnn_weight + alpha * new_gnn_weight
            
            # Ensure sum to 1
            total_weight = self.rule_weight + self.gnn_weight
            self.rule_weight /= total_weight
            self.gnn_weight /= total_weight
