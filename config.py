"""
Configuration management for fraud detection system.
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Application
    app_name: str = Field(default="fraud_detection_gnn", env="APP_NAME")
    environment: str = Field(default="development", env="ENVIRONMENT")
    debug: bool = Field(default=False, env="DEBUG")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    # API
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_workers: int = Field(default=4, env="API_WORKERS")
    
    # PostgreSQL
    postgres_host: str = Field(default="localhost", env="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, env="POSTGRES_PORT")
    postgres_user: str = Field(default="fraud_user", env="POSTGRES_USER")
    postgres_password: str = Field(default="fraud_password", env="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="fraud_detection", env="POSTGRES_DB")
    
    # Redis
    redis_host: str = Field(default="localhost", env="REDIS_HOST")
    redis_port: int = Field(default=6379, env="REDIS_PORT")
    redis_db: int = Field(default=0, env="REDIS_DB")
    redis_password: str = Field(default="", env="REDIS_PASSWORD")
    cache_ttl: int = Field(default=3600, env="CACHE_TTL")
    
    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687", env="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", env="NEO4J_USER")
    neo4j_password: str = Field(default="neo4j_password", env="NEO4J_PASSWORD")
    
    # Kafka/Redpanda
    kafka_bootstrap_servers: str = Field(default="localhost:9092", env="KAFKA_BOOTSTRAP_SERVERS")
    kafka_consumer_group: str = Field(default="fraud-detection", env="KAFKA_CONSUMER_GROUP")
    kafka_topics_transactions: str = Field(default="transactions", env="KAFKA_TOPICS_TRANSACTIONS")
    kafka_topics_fraud_scores: str = Field(default="fraud-scores", env="KAFKA_TOPICS_FRAUD_SCORES")
    kafka_topics_fraud_decisions: str = Field(default="fraud-decisions", env="KAFKA_TOPICS_FRAUD_DECISIONS")
    kafka_topics_analyst_feedback: str = Field(default="analyst-feedback", env="KAFKA_TOPICS_ANALYST_FEEDBACK")
    
    # Celery
    celery_broker_url: str = Field(default="redis://localhost:6379/0", env="CELERY_BROKER_URL")
    celery_result_backend: str = Field(default="redis://localhost:6379/0", env="CELERY_RESULT_BACKEND")
    
    # Model
    model_path: str = Field(default="./data/models/fraud_gnn_model.pt", env="MODEL_PATH")
    model_retrain_threshold: int = Field(default=10000, env="MODEL_RETRAIN_THRESHOLD")
    fraud_score_threshold: float = Field(default=0.7, env="FRAUD_SCORE_THRESHOLD")
    
    # Feature Engineering
    velocity_window_hours: int = Field(default=24, env="VELOCITY_WINDOW_HOURS")
    max_transaction_history: int = Field(default=1000, env="MAX_TRANSACTION_HISTORY")
    
    # Rules Engine
    enable_rule_engine: bool = Field(default=True, env="ENABLE_RULE_ENGINE")
    rule_engine_weight: float = Field(default=0.3, env="RULE_ENGINE_WEIGHT")
    gnn_model_weight: float = Field(default=0.7, env="GNN_MODEL_WEIGHT")
    
    @property
    def database_url(self) -> str:
        """PostgreSQL connection URL."""
        return f"postgresql://{self.postgres_user}:{self.postgres_password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
    
    @property
    def redis_url(self) -> str:
        """Redis connection URL."""
        if self.redis_password:
            return f"redis://:{self.redis_password}@{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"
    
    @property
    def kafka_servers_list(self) -> List[str]:
        """Kafka bootstrap servers as list."""
        return self.kafka_bootstrap_servers.split(",")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()
