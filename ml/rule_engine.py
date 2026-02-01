"""
Rule-based fraud detection engine.
Fast path for obvious fraud patterns before GNN inference.
"""
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import numpy as np


class RuleEngine:
    """
    Rule-based fraud detection system.
    Catches known patterns quickly without ML inference.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or self._default_config()
        self.blacklist_users = set()
        self.blacklist_devices = set()
        self.blacklist_ips = set()
        
    def _default_config(self) -> Dict:
        """Default rule configuration."""
        return {
            # Velocity thresholds
            'max_txns_per_hour': 5,
            'max_txns_per_day': 20,
            'max_amount_per_hour': 5000,
            'max_amount_per_day': 20000,
            
            # Amount thresholds
            'high_amount_threshold': 5000,
            'suspicious_round_amount': 1000,
            
            # Card testing
            'card_testing_amount': 10,  # Small amounts
            'card_testing_count': 3,  # Multiple small transactions
            
            # Geographic
            'high_risk_countries': ['NG', 'RU', 'CN', 'PK'],
            
            # Merchant
            'high_risk_categories': ['gambling', 'crypto', 'adult', 'jewelry'],
        }
    
    def evaluate(self, transaction: Dict, historical: Dict = None) -> Tuple[float, List[str]]:
        """
        Evaluate transaction against rule set.
        
        Returns:
            (score, triggered_rules) where score is 0-1 and triggered_rules is list of rule names
        """
        triggered_rules = []
        risk_scores = []
        
        # Blacklist rules (highest priority)
        score, rules = self._check_blacklists(transaction)
        if score > 0:
            risk_scores.append(score)
            triggered_rules.extend(rules)
        
        # Velocity rules
        if historical:
            score, rules = self._check_velocity(transaction, historical)
            if score > 0:
                risk_scores.append(score)
                triggered_rules.extend(rules)
        
        # Amount-based rules
        score, rules = self._check_amount_patterns(transaction)
        if score > 0:
            risk_scores.append(score)
            triggered_rules.extend(rules)
        
        # Card testing detection
        if historical:
            score, rules = self._check_card_testing(transaction, historical)
            if score > 0:
                risk_scores.append(score)
                triggered_rules.extend(rules)
        
        # Geographic rules
        score, rules = self._check_geographic(transaction)
        if score > 0:
            risk_scores.append(score)
            triggered_rules.extend(rules)
        
        # Merchant category rules
        score, rules = self._check_merchant_risk(transaction)
        if score > 0:
            risk_scores.append(score)
            triggered_rules.extend(rules)
        
        # Account takeover patterns
        if historical:
            score, rules = self._check_account_takeover(transaction, historical)
            if score > 0:
                risk_scores.append(score)
                triggered_rules.extend(rules)
        
        # Aggregate scores (max or average)
        final_score = max(risk_scores) if risk_scores else 0.0
        
        return final_score, triggered_rules
    
    def _check_blacklists(self, txn: Dict) -> Tuple[float, List[str]]:
        """Check if user/device/IP is blacklisted."""
        rules = []
        
        if txn.get('user_id') in self.blacklist_users:
            rules.append('BLACKLIST_USER')
        if txn.get('device_id') in self.blacklist_devices:
            rules.append('BLACKLIST_DEVICE')
        if txn.get('ip_address') in self.blacklist_ips:
            rules.append('BLACKLIST_IP')
        
        return 1.0 if rules else 0.0, rules
    
    def _check_velocity(self, txn: Dict, historical: Dict) -> Tuple[float, List[str]]:
        """Check transaction velocity rules."""
        rules = []
        user_id = txn.get('user_id')
        timestamp = txn.get('timestamp')
        amount = txn.get('amount', 0)
        
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        
        # Get user's recent transactions
        user_txns = historical.get('user_transactions', {}).get(user_id, [])
        
        # Count in last hour
        hour_ago = timestamp - timedelta(hours=1)
        txns_last_hour = [t for t in user_txns if t['timestamp'] > hour_ago]
        count_1h = len(txns_last_hour)
        amount_1h = sum(t['amount'] for t in txns_last_hour)
        
        # Count in last day
        day_ago = timestamp - timedelta(days=1)
        txns_last_day = [t for t in user_txns if t['timestamp'] > day_ago]
        count_24h = len(txns_last_day)
        amount_24h = sum(t['amount'] for t in txns_last_day)
        
        # Evaluate thresholds
        if count_1h >= self.config['max_txns_per_hour']:
            rules.append(f'VELOCITY_COUNT_1H ({count_1h} txns)')
        if count_24h >= self.config['max_txns_per_day']:
            rules.append(f'VELOCITY_COUNT_24H ({count_24h} txns)')
        if amount_1h >= self.config['max_amount_per_hour']:
            rules.append(f'VELOCITY_AMOUNT_1H (${amount_1h:.2f})')
        if amount_24h >= self.config['max_amount_per_day']:
            rules.append(f'VELOCITY_AMOUNT_24H (${amount_24h:.2f})')
        
        # Calculate risk score based on severity
        score = 0.0
        if count_1h >= self.config['max_txns_per_hour']:
            score = max(score, 0.8)
        if amount_1h >= self.config['max_amount_per_hour']:
            score = max(score, 0.7)
        if count_24h >= self.config['max_txns_per_day'] * 1.5:
            score = max(score, 0.9)
        
        return score, rules
    
    def _check_amount_patterns(self, txn: Dict) -> Tuple[float, List[str]]:
        """Check suspicious amount patterns."""
        rules = []
        amount = txn.get('amount', 0)
        
        # High amount
        if amount >= self.config['high_amount_threshold']:
            rules.append(f'HIGH_AMOUNT (${amount:.2f})')
        
        # Round amount (common in fraud)
        if amount >= self.config['suspicious_round_amount'] and amount % 100 == 0:
            rules.append(f'ROUND_AMOUNT (${amount:.2f})')
        
        # Very small amount (card testing)
        if amount < self.config['card_testing_amount']:
            rules.append(f'SMALL_AMOUNT (${amount:.2f})')
        
        score = 0.6 if 'HIGH_AMOUNT' in str(rules) else 0.3 if rules else 0.0
        return score, rules
    
    def _check_card_testing(self, txn: Dict, historical: Dict) -> Tuple[float, List[str]]:
        """Detect card testing patterns (multiple small transactions)."""
        rules = []
        user_id = txn.get('user_id')
        timestamp = txn.get('timestamp')
        amount = txn.get('amount', 0)
        
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        
        # Look for multiple small transactions in short time
        user_txns = historical.get('user_transactions', {}).get(user_id, [])
        hour_ago = timestamp - timedelta(hours=1)
        recent_small_txns = [
            t for t in user_txns 
            if t['timestamp'] > hour_ago and t['amount'] < self.config['card_testing_amount']
        ]
        
        if len(recent_small_txns) >= self.config['card_testing_count']:
            rules.append(f'CARD_TESTING ({len(recent_small_txns)} small txns)')
            return 0.85, rules
        
        return 0.0, rules
    
    def _check_geographic(self, txn: Dict) -> Tuple[float, List[str]]:
        """Check geographic risk factors."""
        rules = []
        
        ip_country = txn.get('ip_country')
        billing_country = txn.get('billing_country')
        
        # Country mismatch
        if ip_country and billing_country and ip_country != billing_country:
            rules.append(f'GEO_MISMATCH ({ip_country} != {billing_country})')
        
        # High-risk country
        if ip_country in self.config['high_risk_countries']:
            rules.append(f'HIGH_RISK_COUNTRY ({ip_country})')
        
        score = 0.6 if 'HIGH_RISK_COUNTRY' in str(rules) else 0.4 if rules else 0.0
        return score, rules
    
    def _check_merchant_risk(self, txn: Dict) -> Tuple[float, List[str]]:
        """Check merchant category risk."""
        rules = []
        
        # This would come from merchant data
        merchant_category = txn.get('merchant_category', '').lower()
        
        if merchant_category in self.config['high_risk_categories']:
            rules.append(f'HIGH_RISK_MERCHANT ({merchant_category})')
            return 0.5, rules
        
        return 0.0, rules
    
    def _check_account_takeover(self, txn: Dict, historical: Dict) -> Tuple[float, List[str]]:
        """Detect potential account takeover."""
        rules = []
        user_id = txn.get('user_id')
        device_id = txn.get('device_id')
        
        # New device for existing user
        user_devices = historical.get('user_devices', {}).get(user_id, [])
        user_data = historical.get('users', {}).get(user_id, {})
        
        is_new_device = device_id not in user_devices
        is_established_user = user_data.get('account_age_days', 0) > 30
        
        if is_new_device and is_established_user:
            rules.append('NEW_DEVICE_ESTABLISHED_USER')
            
            # Higher risk if also high amount
            if txn.get('amount', 0) > 1000:
                rules.append('NEW_DEVICE_HIGH_AMOUNT')
                return 0.75, rules
            return 0.5, rules
        
        return 0.0, rules
    
    def add_to_blacklist(self, entity_type: str, entity_id: str):
        """Add entity to blacklist."""
        if entity_type == 'user':
            self.blacklist_users.add(entity_id)
        elif entity_type == 'device':
            self.blacklist_devices.add(entity_id)
        elif entity_type == 'ip':
            self.blacklist_ips.add(entity_id)
