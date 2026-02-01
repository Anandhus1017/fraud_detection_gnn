"""
Database models for fraud detection system.
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, ForeignKey, Text, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()


class User(Base):
    """User entity."""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255))
    account_created_at = Column(DateTime, nullable=False)
    country = Column(String(3))
    risk_score = Column(Float, default=0.0)
    total_transactions = Column(Integer, default=0)
    total_amount = Column(Float, default=0.0)
    fraud_count = Column(Integer, default=0)
    
    transactions = relationship("Transaction", back_populates="user")


class Merchant(Base):
    """Merchant entity."""
    __tablename__ = "merchants"
    
    id = Column(Integer, primary_key=True, index=True)
    merchant_id = Column(String(100), unique=True, nullable=False, index=True)
    name = Column(String(255))
    category = Column(String(100))
    country = Column(String(3))
    risk_score = Column(Float, default=0.0)
    total_transactions = Column(Integer, default=0)
    fraud_rate = Column(Float, default=0.0)
    
    transactions = relationship("Transaction", back_populates="merchant")


class Device(Base):
    """Device entity."""
    __tablename__ = "devices"
    
    id = Column(Integer, primary_key=True, index=True)
    device_id = Column(String(100), unique=True, nullable=False, index=True)
    device_type = Column(String(50))
    os = Column(String(50))
    browser = Column(String(50))
    first_seen = Column(DateTime, nullable=False)
    ip_address = Column(String(45))
    user_agent = Column(Text)
    risk_score = Column(Float, default=0.0)
    
    transactions = relationship("Transaction", back_populates="device")


class PaymentMethod(Base):
    """Payment method entity."""
    __tablename__ = "payment_methods"
    
    id = Column(Integer, primary_key=True, index=True)
    payment_method_id = Column(String(100), unique=True, nullable=False, index=True)
    method_type = Column(String(50))  # credit_card, debit_card, bank_transfer, etc.
    last_four = Column(String(4))
    bin = Column(String(6))
    issuing_bank = Column(String(100))
    card_country = Column(String(3))
    risk_score = Column(Float, default=0.0)
    
    transactions = relationship("Transaction", back_populates="payment_method")


class Transaction(Base):
    """Transaction entity - the core of the fraud detection system."""
    __tablename__ = "transactions"
    
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(String(100), unique=True, nullable=False, index=True)
    
    # Foreign keys
    user_id = Column(String(100), ForeignKey("users.user_id"), nullable=False, index=True)
    merchant_id = Column(String(100), ForeignKey("merchants.merchant_id"), nullable=False, index=True)
    device_id = Column(String(100), ForeignKey("devices.device_id"), nullable=False, index=True)
    payment_method_id = Column(String(100), ForeignKey("payment_methods.payment_method_id"), nullable=False, index=True)
    
    # Transaction details
    amount = Column(Float, nullable=False)
    currency = Column(String(3), default="USD")
    timestamp = Column(DateTime, nullable=False, index=True)
    
    # Location
    ip_country = Column(String(3))
    billing_country = Column(String(3))
    
    # Fraud detection
    fraud_score = Column(Float)
    rule_score = Column(Float)
    gnn_score = Column(Float)
    is_fraud = Column(Boolean, default=False, index=True)
    fraud_type = Column(String(50))  # account_takeover, card_testing, friendly_fraud, etc.
    
    # Decision
    decision = Column(String(20))  # approved, declined, review
    reviewed_by_analyst = Column(Boolean, default=False)
    analyst_label = Column(Boolean)  # True=fraud, False=legit, None=not reviewed
    
    # Metadata
    processed_at = Column(DateTime)
    
    # Relationships
    user = relationship("User", back_populates="transactions")
    merchant = relationship("Merchant", back_populates="transactions")
    device = relationship("Device", back_populates="transactions")
    payment_method = relationship("PaymentMethod", back_populates="transactions")
    
    # Indexes for performance
    __table_args__ = (
        Index('idx_transaction_timestamp', 'timestamp'),
        Index('idx_transaction_fraud', 'is_fraud', 'timestamp'),
        Index('idx_transaction_user_time', 'user_id', 'timestamp'),
    )


class FraudLabel(Base):
    """Analyst feedback and labels for training."""
    __tablename__ = "fraud_labels"
    
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(String(100), ForeignKey("transactions.transaction_id"), nullable=False, index=True)
    is_fraud = Column(Boolean, nullable=False)
    fraud_type = Column(String(50))
    labeled_by = Column(String(100))
    labeled_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    confidence = Column(Float)  # Analyst confidence 0-1
    notes = Column(Text)
    
    
class ModelPerformance(Base):
    """Track model performance over time."""
    __tablename__ = "model_performance"
    
    id = Column(Integer, primary_key=True, index=True)
    model_version = Column(String(50), nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    
    # Metrics
    auc_roc = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    false_positive_rate = Column(Float)
    
    # Dataset info
    training_samples = Column(Integer)
    test_samples = Column(Integer)
    fraud_rate = Column(Float)
    
    notes = Column(Text)
