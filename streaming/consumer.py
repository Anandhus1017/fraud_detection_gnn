"""
Fraud detection consumer - Real-time transaction processing.
Consumes transactions, runs fraud detection, publishes decisions.
"""
from kafka import KafkaConsumer
from kafka.errors import KafkaError
import json
import logging
from typing import Dict, Optional
from datetime import datetime
import asyncio

from streaming.config import StreamingConfig, get_topic_name
from streaming.producer import DecisionPublisher
from ml.rule_engine import RuleEngine
from ml.ensemble import FraudEnsemble
from services.cache_service import CacheService

logger = logging.getLogger(__name__)


class FraudDetectionConsumer:
    """
    Real-time fraud detection consumer.
    
    Flow:
    1. Consume transaction from Redpanda
    2. Check cache for user/merchant features
    3. Run rule engine (fast path)
    4. Run GNN if needed
    5. Ensemble decision
    6. Publish to decisions topic
    """
    
    def __init__(self, gnn_inference_engine=None):
        self.consumer = KafkaConsumer(
            get_topic_name('transactions'),
            **StreamingConfig.CONSUMER_CONFIG,
            value_deserializer=lambda m: json.loads(m.decode('utf-8'))
        )
        
        self.decision_publisher = DecisionPublisher()
        self.cache_service = CacheService()
        self.rule_engine = RuleEngine()
        self.ensemble = FraudEnsemble()
        self.gnn_inference = gnn_inference_engine  # Will be set after model load
        
        self.processed_count = 0
        self.high_risk_count = 0
        
    def start(self):
        """Start consuming and processing transactions."""
        logger.info("Fraud detection consumer started")
        
        try:
            for message in self.consumer:
                try:
                    transaction = message.value
                    self.process_transaction(transaction)
                    
                    # Manual commit after processing
                    self.consumer.commit()
                    
                    self.processed_count += 1
                    if self.processed_count % 100 == 0:
                        logger.info(
                            f"Processed {self.processed_count} transactions. "
                            f"High risk: {self.high_risk_count}"
                        )
                        
                except Exception as e:
                    logger.error(f"Error processing transaction: {e}", exc_info=True)
                    # Don't commit on error to retry
                    
        except KeyboardInterrupt:
            logger.info("Consumer interrupted by user")
        finally:
            self.close()
    
    def process_transaction(self, transaction: Dict):
        """
        Process a single transaction through the fraud detection pipeline.
        """
        transaction_id = transaction.get('transaction_id')
        logger.debug(f"Processing transaction {transaction_id}")
        
        start_time = datetime.utcnow()
        
        # Step 1: Get historical data from cache
        historical_data = self._get_historical_data(transaction)
        
        # Step 2: Run rule engine (fast path)
        rule_score, triggered_rules = self.rule_engine.evaluate(transaction, historical_data)
        
        # Step 3: Run GNN inference if available
        gnn_score = 0.5  # Default
        if self.gnn_inference:
            try:
                gnn_score = self.gnn_inference.predict(transaction, historical_data)
            except Exception as e:
                logger.warning(f"GNN inference failed for {transaction_id}: {e}")
                # Fallback to rule engine only
                gnn_score = rule_score
        
        # Step 4: Ensemble decision
        decision_result = self.ensemble.predict(rule_score, gnn_score, triggered_rules)
        
        # Calculate processing time
        processing_time_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        
        # Step 5: Publish score
        score_data = {
            **decision_result,
            'processing_time_ms': processing_time_ms,
            'timestamp': datetime.utcnow().isoformat(),
        }
        self.decision_publisher.publish_score(transaction_id, score_data)
        
        # Step 6: Publish decision
        self.decision_publisher.publish_decision(transaction_id, {
            'decision': decision_result['decision'],
            'fraud_score': decision_result['fraud_score'],
            'risk_level': decision_result['risk_level'],
            'timestamp': datetime.utcnow().isoformat(),
        })
        
        # Update stats
        if decision_result['risk_level'] == 'high':
            self.high_risk_count += 1
        
        logger.info(
            f"Transaction {transaction_id}: {decision_result['decision']} "
            f"(score: {decision_result['fraud_score']:.3f}, "
            f"time: {processing_time_ms:.1f}ms)"
        )
    
    def _get_historical_data(self, transaction: Dict) -> Dict:
        """
        Get historical data from cache for feature engineering.
        Falls back to database if not in cache.
        """
        user_id = transaction.get('user_id')
        merchant_id = transaction.get('merchant_id')
        device_id = transaction.get('device_id')
        
        # Try to get from cache first
        user_data = self.cache_service.get_user_features(user_id)
        merchant_data = self.cache_service.get_merchant_features(merchant_id)
        device_data = self.cache_service.get_device_features(device_id)
        
        # Get transaction history
        user_transactions = self.cache_service.get_user_transaction_history(user_id)
        
        return {
            'users': {user_id: user_data} if user_data else {},
            'merchants': {merchant_id: merchant_data} if merchant_data else {},
            'devices': {device_id: device_data} if device_data else {},
            'user_transactions': {user_id: user_transactions} if user_transactions else {},
            # Additional mappings for behavioral features
            'user_merchants': {},  # Would be populated from cache/DB
            'user_devices': {},
            'user_payment_methods': {},
            'device_users': {},
        }
    
    def close(self):
        """Close consumer and publisher."""
        logger.info(f"Closing consumer. Processed {self.processed_count} transactions.")
        self.consumer.close()
        self.decision_publisher.close()
        logger.info("Consumer closed")


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Start consumer
    consumer = FraudDetectionConsumer()
    consumer.start()
