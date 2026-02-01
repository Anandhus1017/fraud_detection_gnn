"""
Transaction endpoints for fraud detection.
Real-time and batch fraud scoring.
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List
import logging
from datetime import datetime

from models.schemas import TransactionCreate, TransactionScore
from streaming.producer import TransactionProducer, DecisionPublisher
from ml.rule_engine import RuleEngine
from ml.ensemble import FraudEnsemble
from services.cache_service import CacheService

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize services (in production, use dependency injection)
transaction_producer = TransactionProducer()
cache_service = CacheService()
rule_engine = RuleEngine()
ensemble = FraudEnsemble()


@router.post("/transactions/score", response_model=TransactionScore)
async def score_transaction(transaction: TransactionCreate):
    """
    Score a single transaction for fraud in real-time.
    
    This is a synchronous endpoint that immediately returns the fraud score.
    Alternative flow: Publish to Redpanda and get async result.
    """
    try:
        transaction_dict = transaction.model_dump()
        
        # Get historical data from cache
        historical = _get_historical_data(transaction_dict)
        
        # Run rule engine
        rule_score, triggered_rules = rule_engine.evaluate(transaction_dict, historical)
        
        # For demo, use rule score as GNN score
        # In production, this would call actual GNN inference
        gnn_score = rule_score * 0.8  # Simulated GNN score
        
        # Ensemble decision
        result = ensemble.predict(rule_score, gnn_score, triggered_rules)
        
        # Cache the result
        cache_service.cache_fraud_score(transaction.transaction_id, result)
        
        # Determine fraud risk category
        fraud_risk = _risk_category(result['fraud_score'])
        
        response = TransactionScore(
            transaction_id=transaction.transaction_id,
            fraud_score=result['fraud_score'],
            rule_score=result['rule_score'],
            gnn_score=result['gnn_score'],
            decision=result['decision'],
            fraud_risk=fraud_risk,
            explanation=result['explanation'],
            processed_at=datetime.utcnow()
        )
        
        logger.info(
            f"Scored transaction {transaction.transaction_id}: "
            f"{result['decision']} (score: {result['fraud_score']:.3f})"
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Error scoring transaction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error scoring transaction: {str(e)}")


@router.post("/transactions/score-async")
async def score_transaction_async(transaction: TransactionCreate, background_tasks: BackgroundTasks):
    """
    Submit transaction for async fraud scoring via Redpanda.
    Returns immediately with job ID.
    """
    try:
        transaction_dict = transaction.model_dump()
        
        # Publish to Redpanda for async processing
        success = transaction_producer.publish_transaction(transaction_dict)
        
        if not success:
            raise HTTPException(status_code=500, detail="Failed to publish transaction")
        
        return {
            "transaction_id": transaction.transaction_id,
            "status": "submitted",
            "message": "Transaction submitted for fraud detection",
            "check_url": f"/api/v1/transactions/{transaction.transaction_id}/result"
        }
        
    except Exception as e:
        logger.error(f"Error submitting transaction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/transactions/batch")
async def score_batch(transactions: List[TransactionCreate]):
    """
    Score multiple transactions in batch.
    Publishes to Redpanda for processing.
    """
    try:
        transaction_dicts = [t.model_dump() for t in transactions]
        
        # Publish batch to Redpanda
        success_count = transaction_producer.publish_batch(transaction_dicts)
        
        return {
            "submitted": success_count,
            "total": len(transactions),
            "status": "processing",
            "message": f"Submitted {success_count}/{len(transactions)} transactions for fraud detection"
        }
        
    except Exception as e:
        logger.error(f"Error processing batch: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/transactions/{transaction_id}/result")
async def get_transaction_result(transaction_id: str):
    """Get fraud detection result for a transaction."""
    try:
        # Check cache first
        cached_result = cache_service.get_cached_score(transaction_id)
        
        if cached_result:
            return {
                "transaction_id": transaction_id,
                "status": "completed",
                "result": cached_result
            }
        else:
            return {
                "transaction_id": transaction_id,
                "status": "processing",
                "message": "Result not yet available"
            }
            
    except Exception as e:
        logger.error(f"Error getting result: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _get_historical_data(transaction: dict) -> dict:
    """Get historical data from cache."""
    user_id = transaction.get('user_id')
    merchant_id = transaction.get('merchant_id')
    device_id = transaction.get('device_id')
    
    return {
        'users': {user_id: cache_service.get_user_features(user_id) or {}},
        'merchants': {merchant_id: cache_service.get_merchant_features(merchant_id) or {}},
        'devices': {device_id: cache_service.get_device_features(device_id) or {}},
        'user_transactions': {user_id: cache_service.get_user_transaction_history(user_id)},
    }


def _risk_category(score: float) -> str:
    """Convert score to risk category."""
    if score >= 0.7:
        return "high"
    elif score >= 0.4:
        return "medium"
    else:
        return "low"
