"""
Redpanda/Kafka configuration and topic management.
"""
from kafka import KafkaAdminClient
from kafka.admin import NewTopic
from kafka.errors import TopicAlreadyExistsError
from typing import List
from config import settings
import logging

logger = logging.getLogger(__name__)


class StreamingConfig:
    """Redpanda/Kafka streaming configuration."""
    
    # Topic configurations
    TOPICS = {
        'transactions': {
            'partitions': 10,
            'replication_factor': 3,
            'retention_ms': 7 * 24 * 60 * 60 * 1000,  # 7 days
        },
        'fraud-scores': {
            'partitions': 10,
            'replication_factor': 3,
            'retention_ms': 30 * 24 * 60 * 60 * 1000,  # 30 days
        },
        'fraud-decisions': {
            'partitions': 10,
            'replication_factor': 3,
            'retention_ms': 90 * 24 * 60 * 60 * 1000,  # 90 days (compliance)
        },
        'analyst-feedback': {
            'partitions': 3,
            'replication_factor': 3,
            'retention_ms': 365 * 24 * 60 * 60 * 1000,  # 1 year
        },
    }
    
    # Producer configuration
    PRODUCER_CONFIG = {
        'bootstrap_servers': settings.kafka_servers_list,
        'acks': 'all',  # Wait for all replicas
        'compression_type': 'snappy',
        'max_in_flight_requests_per_connection': 5,
        'retries': 3,
        'linger_ms': 10,  # Batch for 10ms
        'batch_size': 32768,  # 32KB batches
    }
    
    # Consumer configuration
    CONSUMER_CONFIG = {
        'bootstrap_servers': settings.kafka_servers_list,
        'group_id': settings.kafka_consumer_group,
        'auto_offset_reset': 'earliest',
        'enable_auto_commit': False,  # Manual commit for exactly-once
        'max_poll_records': 500,
        'session_timeout_ms': 30000,
    }
    
    @classmethod
    def create_topics(cls):
        """Create all required topics if they don't exist."""
        try:
            admin_client = KafkaAdminClient(
                bootstrap_servers=settings.kafka_servers_list,
                client_id='fraud-detection-admin'
            )
            
            topics = []
            for topic_name, config in cls.TOPICS.items():
                topic = NewTopic(
                    name=topic_name,
                    num_partitions=config['partitions'],
                    replication_factor=config['replication_factor'],
                    topic_configs={'retention.ms': str(config['retention_ms'])}
                )
                topics.append(topic)
            
            # Create topics
            result = admin_client.create_topics(topics, validate_only=False)
            
            for topic_name, future in result.topic_futures.items():
                try:
                    future.result()
                    logger.info(f"Topic {topic_name} created successfully")
                except TopicAlreadyExistsError:
                    logger.info(f"Topic {topic_name} already exists")
                except Exception as e:
                    logger.error(f"Failed to create topic {topic_name}: {e}")
            
            admin_client.close()
            
        except Exception as e:
            logger.error(f"Failed to create topics: {e}")
            raise


def get_topic_name(topic_type: str) -> str:
    """Get topic name from configuration."""
    topic_mapping = {
        'transactions': settings.kafka_topics_transactions,
        'fraud-scores': settings.kafka_topics_fraud_scores,
        'fraud-decisions': settings.kafka_topics_fraud_decisions,
        'analyst-feedback': settings.kafka_topics_analyst_feedback,
    }
    return topic_mapping.get(topic_type, topic_type)
