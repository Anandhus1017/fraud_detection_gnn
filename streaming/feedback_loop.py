"""
Feedback loop system - Analyst labels to training data.
Consumes analyst feedback and triggers model retraining.
"""
from kafka import KafkaConsumer
import json
import logging
from typing import Dict, List
from datetime import datetime
from collections import deque

from streaming.config import StreamingConfig, get_topic_name

logger = logging.getLogger(__name__)


class FeedbackLoopSystem:
    """
    Feedback loop for continuous learning.
    
    Flow:
    1. Consume analyst labels from analyst-feedback topic
    2. Merge with transaction data
    3. Store in labeled training dataset
    4. Trigger model retraining when threshold reached
    5. Track labeling quality
    """
    
    def __init__(self, retrain_threshold: int = 10000):
        config = StreamingConfig.CONSUMER_CONFIG.copy()
        config['group_id'] = 'feedback-loop'
        
        self.consumer = KafkaConsumer(
            get_topic_name('analyst-feedback'),
            **config,
            value_deserializer=lambda m: json.loads(m.decode('utf-8'))
        )
        
        self.retrain_threshold = retrain_threshold
        self.labeled_count = 0
        self.label_buffer = []
        
        # Quality tracking
        self.analyst_performance = {}
        self.label_distribution = {'fraud': 0, 'legit': 0}
        
    def start(self):
        """Start processing analyst feedback."""
        logger.info("Feedback loop system started")
        
        try:
            for message in self.consumer:
                try:
                    feedback = message.value
                    self.process_feedback(feedback)
                    
                    self.consumer.commit()
                    
                except Exception as e:
                    logger.error(f"Error processing feedback: {e}", exc_info=True)
                    
        except KeyboardInterrupt:
            logger.info("Feedback loop interrupted")
        finally:
            self.close()
    
    def process_feedback(self, feedback: Dict):
        """Process analyst feedback."""
        transaction_id = feedback.get('transaction_id')
        is_fraud = feedback.get('is_fraud')
        labeled_by = feedback.get('labeled_by')
        
        logger.info(
            f"Received feedback for {transaction_id}: "
            f"{'FRAUD' if is_fraud else 'LEGIT'} by {labeled_by}"
        )
        
        # Add to buffer
        self.label_buffer.append({
            'transaction_id': transaction_id,
            'is_fraud': is_fraud,
            'fraud_type': feedback.get('fraud_type'),
            'labeled_by': labeled_by,
            'labeled_at': feedback.get('labeled_at', datetime.utcnow().isoformat()),
            'confidence': feedback.get('confidence', 1.0),
        })
        
        self.labeled_count += 1
        
        # Update distribution
        if is_fraud:
            self.label_distribution['fraud'] += 1
        else:
            self.label_distribution['legit'] += 1
        
        # Track analyst performance
        if labeled_by not in self.analyst_performance:
            self.analyst_performance[labeled_by] = {
                'total_labels': 0,
                'fraud_labels': 0,
                'avg_confidence': []
            }
        
        self.analyst_performance[labeled_by]['total_labels'] += 1
        if is_fraud:
            self.analyst_performance[labeled_by]['fraud_labels'] += 1
        self.analyst_performance[labeled_by]['avg_confidence'].append(
            feedback.get('confidence', 1.0)
        )
        
        # Check if retraining threshold reached
        if self.labeled_count >= self.retrain_threshold:
            self.trigger_retraining()
    
    def trigger_retraining(self):
        """Trigger model retraining with new labels."""
        logger.info(
            f"Retraining threshold reached ({self.labeled_count} labels). "
            f"Triggering model retraining..."
        )
        
        # Save labeled data for training
        self.save_labeled_data()
        
        # Trigger retraining job (e.g., via Celery)
        # from services.celery_tasks import retrain_model
        # retrain_model.delay()
        
        logger.info("Model retraining triggered")
        
        # Reset counter
        self.labeled_count = 0
        self.label_buffer = []
    
    def save_labeled_data(self):
        """Save labeled data to training dataset."""
        logger.info(f"Saving {len(self.label_buffer)} labeled examples")
        
        # Here you would:
        # 1. Fetch full transaction data for each labeled transaction
        # 2. Merge with labels
        # 3. Store in training dataset (e.g., PostgreSQL, S3, Data Warehouse)
        # 4. Update feature store
        
        # Placeholder implementation
        filename = f"labeled_data_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        with open(f"./data/training/{filename}", 'w') as f:
            json.dump(self.label_buffer, f, indent=2)
        
        logger.info(f"Labeled data saved to {filename}")
    
    def get_labeling_stats(self) -> Dict:
        """Get labeling statistics."""
        analyst_stats = {}
        for analyst, perf in self.analyst_performance.items():
            analyst_stats[analyst] = {
                'total_labels': perf['total_labels'],
                'fraud_labels': perf['fraud_labels'],
                'fraud_rate': perf['fraud_labels'] / max(perf['total_labels'], 1),
                'avg_confidence': sum(perf['avg_confidence']) / max(len(perf['avg_confidence']), 1),
            }
        
        return {
            'total_labels': sum(self.label_distribution.values()),
            'fraud_count': self.label_distribution['fraud'],
            'legit_count': self.label_distribution['legit'],
            'fraud_rate': self.label_distribution['fraud'] / max(sum(self.label_distribution.values()), 1),
            'analyst_performance': analyst_stats,
        }
    
    def close(self):
        """Close consumer."""
        if self.label_buffer:
            self.save_labeled_data()
        self.consumer.close()
        logger.info("Feedback loop closed")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    feedback_loop = FeedbackLoopSystem()
    feedback_loop.start()
