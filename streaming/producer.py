"""
Transaction event producer for Redpanda.
Publishes transactions to the streaming platform.
"""
from kafka import KafkaProducer
from kafka.errors import KafkaError
import json
import logging
from typing import Dict, Optional
from datetime import datetime
from streaming.config import StreamingConfig, get_topic_name

logger = logging.getLogger(__name__)


class TransactionProducer:
    """Produces transaction events to Redpanda."""
    
    def __init__(self):
        self.producer = KafkaProducer(
            **StreamingConfig.PRODUCER_CONFIG,
            value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None
        )
        self.topic = get_topic_name('transactions')
        
    def publish_transaction(self, transaction: Dict) -> bool:
        """
        Publish a transaction event to Redpanda.
        
        Args:
            transaction: Transaction dictionary
            
        Returns:
            True if published successfully
        """
        try:
            # Use transaction_id as key for partitioning
            key = transaction.get('transaction_id', '')
            
            # Add metadata
            event = {
                **transaction,
                'event_type': 'transaction',
                'published_at': datetime.utcnow().isoformat(),
            }
            
            # Async send with callback
            future = self.producer.send(
                self.topic,
                key=key,
                value=event
            )
            
            # Add callback for success/failure
            future.add_callback(self._on_send_success)
            future.add_errback(self._on_send_error)
            
            # Flush to ensure sent (for critical transactions)
            # For higher throughput, remove flush and let batching work
            # self.producer.flush()
            
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish transaction {transaction.get('transaction_id')}: {e}")
            return False
    
    def publish_batch(self, transactions: list) -> int:
        """
        Publish multiple transactions in batch.
        
        Returns:
            Number of successfully published transactions
        """
        success_count = 0
        
        for txn in transactions:
            if self.publish_transaction(txn):
                success_count += 1
        
        # Flush all pending messages
        self.producer.flush()
        
        logger.info(f"Published {success_count}/{len(transactions)} transactions")
        return success_count
    
    def _on_send_success(self, record_metadata):
        """Callback for successful send."""
        logger.debug(
            f"Transaction published to {record_metadata.topic} "
            f"partition {record_metadata.partition} offset {record_metadata.offset}"
        )
    
    def _on_send_error(self, exc):
        """Callback for send error."""
        logger.error(f"Failed to publish transaction: {exc}")
    
    def close(self):
        """Close producer and flush pending messages."""
        self.producer.flush()
        self.producer.close()
        logger.info("Transaction producer closed")


class DecisionPublisher:
    """Publishes fraud decisions and scores to Redpanda."""
    
    def __init__(self):
        self.producer = KafkaProducer(
            **StreamingConfig.PRODUCER_CONFIG,
            value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None
        )
        self.scores_topic = get_topic_name('fraud-scores')
        self.decisions_topic = get_topic_name('fraud-decisions')
        
    def publish_score(self, transaction_id: str, score_data: Dict) -> bool:
        """Publish fraud score to fraud-scores topic."""
        try:
            event = {
                'transaction_id': transaction_id,
                'event_type': 'fraud_score',
                'published_at': datetime.utcnow().isoformat(),
                **score_data
            }
            
            future = self.producer.send(
                self.scores_topic,
                key=transaction_id,
                value=event
            )
            future.add_callback(self._on_send_success)
            future.add_errback(self._on_send_error)
            
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish score for {transaction_id}: {e}")
            return False
    
    def publish_decision(self, transaction_id: str, decision_data: Dict) -> bool:
        """Publish final fraud decision to fraud-decisions topic."""
        try:
            event = {
                'transaction_id': transaction_id,
                'event_type': 'fraud_decision',
                'published_at': datetime.utcnow().isoformat(),
                **decision_data
            }
            
            future = self.producer.send(
                self.decisions_topic,
                key=transaction_id,
                value=event
            )
            future.add_callback(self._on_send_success)
            future.add_errback(self._on_send_error)
            
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish decision for {transaction_id}: {e}")
            return False
    
    def _on_send_success(self, record_metadata):
        """Callback for successful send."""
        logger.debug(f"Decision published to {record_metadata.topic}")
    
    def _on_send_error(self, exc):
        """Callback for send error."""
        logger.error(f"Failed to publish decision: {exc}")
    
    def close(self):
        """Close producer."""
        self.producer.flush()
        self.producer.close()
