"""
Redis caching service for fast feature lookup.
Critical for low-latency fraud detection.
"""
import redis
import json
import logging
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from config import settings

logger = logging.getLogger(__name__)


class CacheService:
    """
    Redis caching layer for fraud detection features.
    
    Cache Structure:
    - user:{user_id}:features -> User features dict
    - merchant:{merchant_id}:features -> Merchant features
    - device:{device_id}:features -> Device features  
    - user:{user_id}:transactions -> Recent transaction list
    """
    
    def __init__(self):
        self.redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password if settings.redis_password else None,
            decode_responses=True
        )
        self.default_ttl = settings.cache_ttl
        
    def get_user_features(self, user_id: str) -> Optional[Dict]:
        """Get user features from cache."""
        try:
            key = f"user:{user_id}:features"
            data = self.redis_client.get(key)
            return json.loads(data) if data else None
        except Exception as e:
            logger.error(f"Error getting user features for {user_id}: {e}")
            return None
    
    def set_user_features(self, user_id: str, features: Dict, ttl: int = None):
        """Cache user features."""
        try:
            key = f"user:{user_id}:features"
            self.redis_client.setex(
                key,
                ttl or self.default_ttl,
                json.dumps(features)
            )
        except Exception as e:
            logger.error(f"Error setting user features for {user_id}: {e}")
    
    def get_merchant_features(self, merchant_id: str) -> Optional[Dict]:
        """Get merchant features from cache."""
        try:
            key = f"merchant:{merchant_id}:features"
            data = self.redis_client.get(key)
            return json.loads(data) if data else None
        except Exception as e:
            logger.error(f"Error getting merchant features: {e}")
            return None
    
    def set_merchant_features(self, merchant_id: str, features: Dict, ttl: int = None):
        """Cache merchant features."""
        try:
            key = f"merchant:{merchant_id}:features"
            self.redis_client.setex(
                key,
                ttl or self.default_ttl,
                json.dumps(features)
            )
        except Exception as e:
            logger.error(f"Error setting merchant features: {e}")
    
    def get_device_features(self, device_id: str) -> Optional[Dict]:
        """Get device features from cache."""
        try:
            key = f"device:{device_id}:features"
            data = self.redis_client.get(key)
            return json.loads(data) if data else None
        except Exception as e:
            logger.error(f"Error getting device features: {e}")
            return None
    
    def set_device_features(self, device_id: str, features: Dict, ttl: int = None):
        """Cache device features."""
        try:
            key = f"device:{device_id}:features"
            self.redis_client.setex(
                key,
                ttl or self.default_ttl,
                json.dumps(features)
            )
        except Exception as e:
            logger.error(f"Error setting device features: {e}")
    
    def get_user_transaction_history(self, user_id: str, limit: int = 100) -> List[Dict]:
        """Get recent transaction history for user."""
        try:
            key = f"user:{user_id}:transactions"
            # Use Redis list to store recent transactions
            transactions = self.redis_client.lrange(key, 0, limit - 1)
            return [json.loads(txn) for txn in transactions]
        except Exception as e:
            logger.error(f"Error getting transaction history: {e}")
            return []
    
    def add_transaction_to_history(self, user_id: str, transaction: Dict):
        """Add transaction to user's history."""
        try:
            key = f"user:{user_id}:transactions"
            # Add to front of list
            self.redis_client.lpush(key, json.dumps(transaction))
            # Keep only recent N transactions
            self.redis_client.ltrim(key, 0, 999)  # Keep last 1000
            # Set expiry
            self.redis_client.expire(key, self.default_ttl)
        except Exception as e:
            logger.error(f"Error adding transaction to history: {e}")
    
    def increment_velocity_counter(self, user_id: str, window_hours: int = 1) -> int:
        """
        Increment velocity counter for user.
        Returns current count.
        """
        try:
            key = f"velocity:{user_id}:{window_hours}h"
            count = self.redis_client.incr(key)
            # Set expiry if new key
            if count == 1:
                self.redis_client.expire(key, window_hours * 3600)
            return count
        except Exception as e:
            logger.error(f"Error incrementing velocity counter: {e}")
            return 0
    
    def get_velocity_count(self, user_id: str, window_hours: int = 1) -> int:
        """Get current velocity count for user."""
        try:
            key = f"velocity:{user_id}:{window_hours}h"
            count = self.redis_client.get(key)
            return int(count) if count else 0
        except Exception as e:
            logger.error(f"Error getting velocity count: {e}")
            return 0
    
    def cache_fraud_score(self, transaction_id: str, score_data: Dict, ttl: int = 86400):
        """Cache fraud score result."""
        try:
            key = f"fraud_score:{transaction_id}"
            self.redis_client.setex(key, ttl, json.dumps(score_data))
        except Exception as e:
            logger.error(f"Error caching fraud score: {e}")
    
    def get_cached_score(self, transaction_id: str) -> Optional[Dict]:
        """Get cached fraud score."""
        try:
            key = f"fraud_score:{transaction_id}"
            data = self.redis_client.get(key)
            return json.loads(data) if data else None
        except Exception as e:
            logger.error(f"Error getting cached score: {e}")
            return None
    
    def invalidate_user_cache(self, user_id: str):
        """Invalidate all cached data for a user."""
        try:
            keys = [
                f"user:{user_id}:features",
                f"user:{user_id}:transactions",
                f"velocity:{user_id}:*"
            ]
            for key in keys:
                if '*' in key:
                    # Delete all matching keys
                    for k in self.redis_client.scan_iter(match=key):
                        self.redis_client.delete(k)
                else:
                    self.redis_client.delete(key)
            logger.info(f"Invalidated cache for user {user_id}")
        except Exception as e:
            logger.error(f"Error invalidating cache: {e}")
    
    def health_check(self) -> bool:
        """Check if Redis is healthy."""
        try:
            return self.redis_client.ping()
        except Exception as e:
            logger.error(f"Redis health check failed: {e}")
            return False
