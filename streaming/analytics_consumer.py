"""
Analytics and training consumer - Offline processing.
Consumes transactions for feature engineering and model retraining.
"""
from kafka import KafkaConsumer
import json
import logging
from typing import Dict, List
from datetime import datetime
from collections import defaultdict

from streaming.config import StreamingConfig, get_topic_name

logger = logging.getLogger(__name__)


class AnalyticsConsumer:
    """
    Analytics consumer for offline processing.
    Separate consumer group from real-time fraud detection.
    
    Responsibilities:
    - Aggregate transaction data for analytics
    - Feature engineering for model retraining
    - Generate fraud pattern reports
    - No real-time latency requirements
    """
    
    def __init__(self):
        config = StreamingConfig.CONSUMER_CONFIG.copy()
        config['group_id'] = 'fraud-analytics'  # Different group
        
        self.consumer = KafkaConsumer(
            get_topic_name('transactions'),
            get_topic_name('fraud-scores'),
            **config,
            value_deserializer=lambda m: json.loads(m.decode('utf-8'))
        )
        
        self.transaction_buffer = []
        self.score_buffer = []
        self.buffer_size = 1000
        
        # Analytics aggregations
        self.fraud_patterns = defaultdict(int)
        self.hourly_stats = defaultdict(lambda: {'total': 0, 'fraud': 0})
        
    def start(self):
        """Start consuming for analytics."""
        logger.info("Analytics consumer started")
        
        try:
            for message in self.consumer:
                try:
                    event= message.value
                    topic = message.topic
                    
                    if 'transactions' in topic:
                        self.process_transaction(event)
                    elif 'fraud-scores' in topic:
                        self.process_score(event)
                    
                    # Flush buffers periodically
                    if len(self.transaction_buffer) >= self.buffer_size:
                        self.flush_transactions()
                    
                    if len(self.score_buffer) >= self.buffer_size:
                        self.flush_scores()
                    
                    self.consumer.commit()
                    
                except Exception as e:
                    logger.error(f"Error in analytics processing: {e}", exc_info=True)
                    
        except KeyboardInterrupt:
            logger.info("Analytics consumer interrupted")
        finally:
            self.close()
    
    def process_transaction(self, transaction: Dict):
        """Process transaction for analytics."""
        self.transaction_buffer.append(transaction)
        
        # Update hourly stats
        timestamp = transaction.get('timestamp')
        if timestamp:
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            hour_key = timestamp.strftime('%Y-%m-%d-%H')
            self.hourly_stats[hour_key]['total'] += 1
    
    def process_score(self, score_event: Dict):
        """Process fraud score for analytics."""
        self.score_buffer.append(score_event)
        
        # Track fraud patterns
        if score_event.get('decision') == 'declined':
            # Extract pattern indicators
            explanation = score_event.get('explanation', [])
            for rule in explanation:
                if 'VELOCITY' in rule:
                    self.fraud_patterns['velocity'] += 1
                elif 'CARD_TESTING' in rule:
                    self.fraud_patterns['card_testing'] += 1
                elif 'GEO' in rule:
                    self.fraud_patterns['geographic'] += 1
    
    def flush_transactions(self):
        """Flush transaction buffer to storage/processing."""
        logger.info(f"Flushing {len(self.transaction_buffer)} transactions for analytics")
        
        # Here you would:
        # 1. Store in data warehouse
        # 2. Update feature store
        # 3. Trigger model training if threshold reached
        
        self.transaction_buffer = []
    
    def flush_scores(self):
        """Flush score buffer."""
        logger.info(f"Flushing {len(self.score_buffer)} scores for analytics")
        
        # Update model performance metrics
        # Store scores for analysis
        
        self.score_buffer = []
    
    def generate_report(self) -> Dict:
        """Generate analytics report."""
        total_transactions = sum(stats['total'] for stats in self.hourly_stats.values())
        
        return {
            'total_transactions': total_transactions,
            'fraud_patterns': dict(self.fraud_patterns),
            'hourly_stats': dict(self.hourly_stats),
            'generated_at': datetime.utcnow().isoformat(),
        }
    
    def close(self):
        """Close consumer."""
        self.flush_transactions()
        self.flush_scores()
        self.consumer.close()
        logger.info("Analytics consumer closed")
