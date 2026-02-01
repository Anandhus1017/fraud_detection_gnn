"""
Synthetic transaction data generator for testing and training.
Generates realistic transaction patterns including fraud scenarios.
"""
import random
import json
from datetime import datetime, timedelta
from typing import List, Dict
import uuid
import argparse


class SyntheticDataGenerator:
    """
    Generates synthetic transaction data with fraud patterns.
    
    Fraud Scenarios:
    - Velocity attacks (multiple transactions in short time)
    - Card testing (small amount transactions)
    - Account takeover (new device, high amount)
    - Geographic anomalies
    - Fraud rings (connected fraudsters)
    """
    
    def __init__(self, num_users: int = 1000, num_merchants: int = 100):
        self.num_users = num_users
        self.num_merchants = num_merchants
        
        # Generate entity pools
        self.users = self._generate_users()
        self.merchants = self._generate_merchants()
        self.devices = {}
        self.payment_methods = {}
        
    def _generate_users(self) -> List[Dict]:
        """Generate synthetic users."""
        countries = ['US', 'GB', 'CA', 'AU', 'DE', 'FR', 'JP', 'IN']
        users = []
        
        for i in range(self.num_users):
            account_age_days = random.randint(1, 1825)  # 0-5 years
            users.append({
                'user_id': f'user_{i:06d}',
                'email': f'user{i}@example.com',
                'account_created_at': (datetime.utcnow() - timedelta(days=account_age_days)).isoformat(),
                'country': random.choice(countries),
                'account_age_days': account_age_days,
                'total_transactions': random.randint(0, 500),
                'total_amount': random.uniform(0, 50000),
                'fraud_count': 0,
                'risk_score': random.uniform(0, 0.3)  # Most users low risk
            })
        
        return users
    
    def _generate_merchants(self) -> List[Dict]:
        """Generate synthetic merchants."""
        categories = ['retail', 'electronics', 'food', 'travel', 'entertainment', 
                     'gambling', 'crypto', 'jewelry', 'clothing', 'services']
        countries = ['US', 'GB', 'CA', 'AU', 'DE']
        
        merchants = []
        for i in range(self.num_merchants):
            category = random.choice(categories)
            # High-risk categories have higher fraud rates
            fraud_rate = 0.05 if category in ['gambling', 'crypto', 'jewelry'] else 0.01
            
            merchants.append({
                'merchant_id': f'merchant_{i:04d}',
                'name': f'Merchant {i}',
                'category': category,
                'country': random.choice(countries),
                'total_transactions': random.randint(100, 10000),
                'fraud_rate': fraud_rate,
                'risk_score': fraud_rate * 2
            })
        
        return merchants
    
    def generate_transactions(self, count: int, fraud_rate: float = 0.02) -> List[Dict]:
        """
        Generate synthetic transactions.
        
        Args:
            count: Number of transactions to generate
            fraud_rate: Target fraud rate (default 2%)
        """
        transactions = []
        fraud_count = int(count * fraud_rate)
        legit_count = count - fraud_count
        
        # Generate legitimate transactions
        for i in range(legit_count):
            txn = self._generate_legit_transaction(i)
            transactions.append(txn)
        
        # Generate fraudulent transactions
        for i in range(fraud_count):
            fraud_type = random.choice(['velocity', 'card_testing', 'account_takeover', 'geographic'])
            txn = self._generate_fraud_transaction(legit_count + i, fraud_type)
            transactions.append(txn)
        
        # Shuffle transactions
        random.shuffle(transactions)
        
        # Add timestamps in chronological order
        start_time = datetime.utcnow() - timedelta(days=7)
        for i, txn in enumerate(transactions):
            txn['timestamp'] = (start_time + timedelta(seconds=i * 5)).isoformat()
        
        return transactions
    
    def _generate_legit_transaction(self, idx: int) -> Dict:
        """Generate a legitimate transaction."""
        user = random.choice(self.users)
        merchant = random.choice(self.merchants)
        
        # Get or create device and payment method
        device_id = self._get_user_device(user['user_id'])
        payment_id = self._get_user_payment_method(user['user_id'])
        
        # Normal transaction amounts
        amount = random.choice([
            random.uniform(5, 50),    # 50% small purchases
            random.uniform(50, 200),  # 30% medium
            random.uniform(200, 500), # 15% large
            random.uniform(500, 2000) # 5% very large
        ])
        
        return {
            'transaction_id': f'txn_{idx:08d}',
            'user_id': user['user_id'],
            'merchant_id': merchant['merchant_id'],
            'device_id': device_id,
            'payment_method_id': payment_id,
            'amount': round(amount, 2),
            'currency': 'USD',
            'ip_country': user['country'],
            'billing_country': user['country'],
            'merchant_category': merchant['category'],
            'is_fraud': False,
            'fraud_type': None
        }
    
    def _generate_fraud_transaction(self, idx: int, fraud_type: str) -> Dict:
        """Generate a fraudulent transaction."""
        user = random.choice(self.users)
        merchant = random.choice(self.merchants)
        
        if fraud_type == 'velocity':
            # Rapid succession of transactions
            device_id = self._get_user_device(user['user_id'])
            payment_id = self._get_user_payment_method(user['user_id'])
            amount = random.uniform(100, 1000)
            
        elif fraud_type == 'card_testing':
            # Small amount to test card
            device_id = self._get_new_device()
            payment_id = self._get_user_payment_method(user['user_id'])
            amount = random.uniform(1, 10)
            
        elif fraud_type == 'account_takeover':
            # New device, high amount
            device_id = self._get_new_device()
            payment_id = self._get_user_payment_method(user['user_id'])
            amount = random.uniform(500, 5000)
            
        else:  # geographic
            # Different country
            device_id = self._get_user_device(user['user_id'])
            payment_id = self._get_user_payment_method(user['user_id'])
            amount = random.uniform(100, 1000)
            ip_country = random.choice(['NG', 'RU', 'CN', 'PK'])  # High-risk countries
            
            return {
                'transaction_id': f'txn_{idx:08d}',
                'user_id': user['user_id'],
                'merchant_id': merchant['merchant_id'],
                'device_id': device_id,
                'payment_method_id': payment_id,
                'amount': round(amount, 2),
                'currency': 'USD',
                'ip_country': ip_country,
                'billing_country': user['country'],
                'merchant_category': merchant['category'],
                'is_fraud': True,
                'fraud_type': fraud_type
            }
        
        return {
            'transaction_id': f'txn_{idx:08d}',
            'user_id': user['user_id'],
            'merchant_id': merchant['merchant_id'],
            'device_id': device_id,
            'payment_method_id': payment_id,
            'amount': round(amount, 2),
            'currency': 'USD',
            'ip_country': user['country'],
            'billing_country': user['country'],
            'merchant_category': merchant['category'],
            'is_fraud': True,
            'fraud_type': fraud_type
        }
    
    def _get_user_device(self, user_id: str) -> str:
        """Get existing device for user or create new one."""
        if user_id not in self.devices:
            self.devices[user_id] = []
        
        if not self.devices[user_id] or random.random() < 0.1:  # 10% chance new device
            device_id = f'device_{len(self.devices)}_{user_id}'
            self.devices[user_id].append(device_id)
        else:
            device_id = random.choice(self.devices[user_id])
        
        return device_id
    
    def _get_new_device(self) -> str:
        """Create a new device (for fraud scenarios)."""
        return f'device_fraud_{uuid.uuid4().hex[:8]}'
    
    def _get_user_payment_method(self, user_id: str) -> str:
        """Get payment method for user."""
        if user_id not in self.payment_methods:
            self.payment_methods[user_id] = f'pm_{user_id}'
        
        return self.payment_methods[user_id]
    
    def save_to_files(self, transactions: List[Dict], output_dir: str = './data'):
        """Save generated data to JSON files."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save transactions
        with open(f'{output_dir}/transactions.json', 'w') as f:
            json.dump(transactions, f, indent=2)
        
        # Save entities
        with open(f'{output_dir}/users.json', 'w') as f:
            json.dump(self.users, f, indent=2)
        
        with open(f'{output_dir}/merchants.json', 'w') as f:
            json.dump(self.merchants, f, indent=2)
        
        print(f"Generated {len(transactions)} transactions")
        print(f"Fraud count: {sum(1 for t in transactions if t['is_fraud'])}")
        print(f"Fraud rate: {sum(1 for t in transactions if t['is_fraud']) / len(transactions) * 100:.2f}%")
        print(f"Saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate synthetic fraud detection data')
    parser.add_argument('--transactions', type=int, default=100000, help='Number of transactions')
    parser.add_argument('--fraud-rate', type=float, default=0.02, help='Fraud rate (0.02 = 2%)')
    parser.add_argument('--users', type=int, default=1000, help='Number of users')
    parser.add_argument('--merchants', type=int, default=100, help='Number of merchants')
    parser.add_argument('--output', type=str, default='./data', help='Output directory')
    
    args = parser.parse_args()
    
    print(f"Generating {args.transactions} transactions with {args.fraud_rate*100}% fraud rate...")
    
    generator = SyntheticDataGenerator(num_users=args.users, num_merchants=args.merchants)
    transactions = generator.generate_transactions(args.transactions, args.fraud_rate)
    generator.save_to_files(transactions, args.output)
