"""
Pydantic schemas for API request/response validation.
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class TransactionCreate(BaseModel):
    """Transaction creation request."""
    transaction_id: str
    user_id: str
    merchant_id: str
    device_id: str
    payment_method_id: str
    amount: float = Field(gt=0)
    currency: str = Field(default="USD", max_length=3)
    timestamp: datetime
    ip_country: Optional[str] = None
    billing_country: Optional[str] = None


class TransactionScore(BaseModel):
    """Fraud score response."""
    transaction_id: str
    fraud_score: float = Field(ge=0, le=1)
    rule_score: float = Field(ge=0, le=1)
    gnn_score: float = Field(ge=0, le=1)
    decision: str  # approved, declined, review
    fraud_risk: str  # low, medium, high
    explanation: List[str]
    processed_at: datetime
    
    class Config:
        json_schema_extra = {
            "example": {
                "transaction_id": "txn_123456",
                "fraud_score": 0.85,
                "rule_score": 0.90,
                "gnn_score": 0.80,
                "decision": "declined",
                "fraud_risk": "high",
                "explanation": [
                    "Velocity rule triggered: 5 transactions in 1 hour",
                    "GNN detected suspicious device-user connection"
                ],
                "processed_at": "2024-01-30T10:30:00Z"
            }
        }


class FeedbackCreate(BaseModel):
    """Analyst feedback submission."""
    transaction_id: str
    is_fraud: bool
    fraud_type: Optional[str] = None
    labeled_by: str
    confidence: float = Field(ge=0, le=1, default=1.0)
    notes: Optional[str] = None


class FeedbackResponse(BaseModel):
    """Feedback submission response."""
    transaction_id: str
    status: str
    message: str


class AnalyticsResponse(BaseModel):
    """Analytics metrics response."""
    period: str
    fraud_rate: float
    total_transactions: int
    fraud_detected: int
    false_positives: int
    model_accuracy: float


class HealthCheck(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: datetime
    services: dict
