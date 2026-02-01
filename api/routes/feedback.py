"""
Analyst feedback endpoints for human-in-the-loop learning.
"""
from fastapi import APIRouter, HTTPException
from typing import List
import logging
from datetime import datetime
import json

from models.schemas import FeedbackCreate, FeedbackResponse
from streaming.producer import TransactionProducer
from kafka import KafkaProducer
from streaming.config import StreamingConfig, get_topic_name

logger = logging.getLogger(__name__)

router = APIRouter()

# Feedback producer
feedback_producer = KafkaProducer(
    **StreamingConfig.PRODUCER_CONFIG,
    value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8')
)


@router.post("/feedback/label", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackCreate):
    """
    Submit analyst feedback for a transaction.
    Labels get published to feedback topic for model retraining.
    """
    try:
        feedback_dict = feedback.model_dump()
        feedback_dict['labeled_at'] = datetime.utcnow().isoformat()
        
        # Publish to analyst-feedback topic
        feedback_producer.send(
            get_topic_name('analyst-feedback'),
            key=feedback.transaction_id.encode('utf-8'),
            value=feedback_dict
        )
        
        logger.info(
            f"Feedback submitted for {feedback.transaction_id}: "
            f"{'FRAUD' if feedback.is_fraud else 'LEGIT'} by {feedback.labeled_by}"
        )
        
        return FeedbackResponse(
            transaction_id=feedback.transaction_id,
            status="submitted",
            message="Feedback submitted successfully for model training"
        )
        
    except Exception as e:
        logger.error(f"Error submitting feedback: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/feedback/bulk-label")
async def bulk_label(feedbacks: List[FeedbackCreate]):
    """Submit multiple feedback labels in bulk."""
    try:
        success_count = 0
        
        for feedback in feedbacks:
            try:
                feedback_dict = feedback.model_dump()
                feedback_dict['labeled_at'] = datetime.utcnow().isoformat()
                
                feedback_producer.send(
                    get_topic_name('analyst-feedback'),
                    key=feedback.transaction_id.encode('utf-8'),
                    value=feedback_dict
                )
                success_count += 1
                
            except Exception as e:
                logger.error(f"Error labeling {feedback.transaction_id}: {e}")
        
        feedback_producer.flush()
        
        return {
            "submitted": success_count,
            "total": len(feedbacks),
            "message": f"Submitted {success_count}/{len(feedbacks)} labels"
        }
        
    except Exception as e:
        logger.error(f"Error in bulk labeling: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/feedback/queue")
async def get_review_queue(limit: int = 50):
    """
    Get queue of transactions needing analyst review.
    Returns medium-risk transactions that need human decision.
    """
    try:
        # In production, query from database
        # Return transactions with medium risk scores
        
        review_queue = {
            "items": [
                {
                    "transaction_id": f"txn_{1000+i}",
                    "fraud_score": 0.55 + (i * 0.02),
                    "amount": 250.00 + (i * 50),
                    "user_id": f"user_{i}",
                    "merchant_id": f"merchant_{i % 10}",
                    "timestamp": datetime.utcnow().isoformat(),
                    "triggered_rules": ["VELOCITY_COUNT_6H", "NEW_DEVICE"] if i % 2 == 0 else ["HIGH_AMOUNT"],
                    "priority": "medium"
                }
                for i in range(min(limit, 20))
            ],
            "total_pending": 234,
            "high_priority": 12,
            "medium_priority": 156,
            "low_priority": 66
        }
        
        return review_queue
        
    except Exception as e:
        logger.error(f"Error getting review queue: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/feedback/stats")
async def get_labeling_stats():
    """Get labeling statistics and analyst performance."""
    try:
        # In production, query from feedback loop service
        
        stats = {
            "total_labels": 15847,
            "fraud_count": 3421,
            "legit_count": 12426,
            "fraud_rate": 0.216,
            "labels_today": 234,
            "analyst_performance": {
                "analyst_1": {
                    "total_labels": 5234,
                    "fraud_labels": 1128,
                    "fraud_rate": 0.215,
                    "avg_confidence": 0.92
                },
                "analyst_2": {
                    "total_labels": 4812,
                    "fraud_labels": 1045,
                    "fraud_rate": 0.217,
                    "avg_confidence": 0.89
                },
                "analyst_3": {
                    "total_labels": 5801,
                    "fraud_labels": 1248,
                    "fraud_rate": 0.215,
                    "avg_confidence": 0.94
                }
            },
            "model_retrain_in": 4153,  # Labels until next retrain
            "last_retrain": "2024-01-28T10:00:00Z"
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Error getting labeling stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
