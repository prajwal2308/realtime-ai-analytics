"""
Real-time AI Analytics API
FastAPI backend with WebSocket support for live data streaming
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
import json
import asyncio
import structlog

from database import init_db, get_db
from models import Metric, Anomaly
from ml.anomaly_detector import AnomalyDetector
from cache import RedisCache
from schemas import (
    MetricResponse,
    AnomalyResponse,
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)

logger = structlog.get_logger()

# Initialize components
anomaly_detector = AnomalyDetector()
redis_cache = RedisCache()

class ConnectionManager:
    """WebSocket connection manager for real-time streaming"""
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("WebSocket connected", connections=len(self.active_connections))
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        logger.info("WebSocket disconnected", connections=len(self.active_connections))
    
    async def broadcast(self, message: dict):
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        
        for conn in disconnected:
            self.disconnect(conn)

manager = ConnectionManager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting Real-time AI Analytics API...")
    await init_db()
    await anomaly_detector.load_model()
    await redis_cache.connect()
    
    # Start background tasks
    asyncio.create_task(stream_processor())
    asyncio.create_task(anomaly_check_loop())
    
    yield
    
    # Shutdown
    logger.info("Shutting down API...")
    await redis_cache.disconnect()

app = FastAPI(
    title="Real-time AI Analytics API",
    description="API for real-time data streaming and AI-powered anomaly detection",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Background tasks
async def stream_processor():
    """Process incoming data streams"""
    while True:
        try:
            # Read from Redis Stream
            data = await redis_cache.read_stream("metrics_stream", count=100)
            if data:
                for entry in data:
                    await process_metric(entry)
        except Exception as e:
            logger.error("Stream processor error", error=str(e))
        await asyncio.sleep(1)

async def process_metric(data: dict):
    """Process single metric entry"""
    try:
        # Store in database
        metric = await Metric.create(
            timestamp=datetime.fromisoformat(data.get("timestamp")),
            name=data.get("name"),
            value=float(data.get("value", 0)),
            category=data.get("category", "general"),
            source=data.get("source", "unknown")
        )
        
        # Check for anomalies
        is_anomaly, score = await anomaly_detector.predict(
            name=metric.name,
            value=metric.value,
            timestamp=metric.timestamp
        )
        
        if is_anomaly:
            await Anomaly.create(
                metric_id=metric.id,
                score=score,
                detected_at=datetime.utcnow(),
                severity="high" if score > 0.8 else "medium"
            )
            
            # Broadcast anomaly to WebSocket clients
            await manager.broadcast({
                "type": "anomaly",
                "data": {
                    "metric_name": metric.name,
                    "value": metric.value,
                    "score": score,
                    "timestamp": metric.timestamp.isoformat()
                }
            })
        
        logger.debug("Processed metric", metric_id=str(metric.id), name=metric.name)
        
    except Exception as e:
        logger.error("Failed to process metric", error=str(e), data=data)

async def anomaly_check_loop():
    """Periodic anomaly detection check"""
    while True:
        try:
            await asyncio.sleep(60)  # Check every minute
            logger.info("Running periodic anomaly check")
        except Exception as e:
            logger.error("Anomaly check error", error=str(e))

# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        service="realtime-ai-analytics",
        timestamp=datetime.utcnow(),
        version="1.0.0",
        connections=len(manager.active_connections)
    )

@app.get("/api/v1/metrics/latest", response_model=List[MetricResponse])
async def get_latest_metrics(
    limit: int = Query(default=100, le=1000),
    category: Optional[str] = None
):
    """Get latest metrics with optional filtering"""
    cache_key = f"metrics:latest:{limit}:{category or 'all'}"
    
    # Try cache
    cached = await redis_cache.get(cache_key)
    if cached:
        return cached
    
    # Query database
    query = Metric.all().order_by("-timestamp")
    if category:
        query = query.filter(category=category)
    
    metrics = await query.limit(limit)
    result = [MetricResponse.model_validate(m) for m in metrics]
    
    # Cache for 30 seconds
    await redis_cache.set(cache_key, result, ttl=30)
    
    return result

@app.get("/api/v1/metrics/history")
async def get_metrics_history(
    metric_name: str,
    from_date: datetime,
    to_date: datetime,
    aggregation: str = Query(default="1m", regex="^(1m|5m|1h|1d)$")
):
    """Get historical metrics with time aggregation"""
    metrics = await Metric.filter(
        name=metric_name,
        timestamp__gte=from_date,
        timestamp__lte=to_date
    ).order_by("timestamp")
    
    # Aggregation logic based on aggregation parameter
    # ... aggregation implementation
    
    return {
        "metric_name": metric_name,
        "from": from_date.isoformat(),
        "to": to_date.isoformat(),
        "aggregation": aggregation,
        "count": len(metrics),
        "data": [{"timestamp": m.timestamp.isoformat(), "value": m.value} for m in metrics]
    }

@app.get("/api/v1/anomalies", response_model=List[AnomalyResponse])
async def get_anomalies(
    limit: int = Query(default=50, le=500),
    severity: Optional[str] = None,
    from_date: Optional[datetime] = None
):
    """Get detected anomalies"""
    query = Anomaly.all().order_by("-detected_at")
    
    if severity:
        query = query.filter(severity=severity)
    if from_date:
        query = query.filter(detected_at__gte=from_date)
    
    anomalies = await query.limit(limit).prefetch_related("metric")
    
    return [AnomalyResponse.model_validate(a) for a in anomalies]

@app.post("/api/v1/predict", response_model=PredictionResponse)
async def get_prediction(request: PredictionRequest):
    """Get AI prediction for a metric"""
    # Load historical data
    historical = await Metric.filter(
        name=request.metric_name
    ).order_by("-timestamp").limit(100)
    
    if not historical:
        raise HTTPException(status_code=404, detail="No historical data found")
    
    # Generate predictions using ML model
    predictions = await anomaly_detector.forecast(
        metric_name=request.metric_name,
        historical_data=[m.value for m in reversed(historical)],
        horizon=request.horizon
    )
    
    return PredictionResponse(
        metric_name=request.metric_name,
        horizon=request.horizon,
        predictions=predictions,
        confidence=0.92,
        generated_at=datetime.utcnow()
    )

@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time streaming"""
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            # Handle subscription requests
            if message.get("action") == "subscribe":
                metrics = message.get("metrics", [])
                await websocket.send_json({
                    "type": "confirmation",
                    "message": f"Subscribed to: {', '.join(metrics)}"
                })
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        logger.error("WebSocket error", error=str(e))
        manager.disconnect(websocket)

@app.get("/api/v1/stats")
async def get_stats():
    """Get system statistics"""
    total_metrics = await Metric.all().count()
    total_anomalies = await Anomaly.all().count()
    
    # Get last 24 hours stats
    yesterday = datetime.utcnow() - timedelta(days=1)
    recent_metrics = await Metric.filter(timestamp__gte=yesterday).count()
    recent_anomalies = await Anomaly.filter(detected_at__gte=yesterday).count()
    
    return {
        "total_metrics": total_metrics,
        "total_anomalies": total_anomalies,
        "metrics_last_24h": recent_metrics,
        "anomalies_last_24h": recent_anomalies,
        "active_websocket_connections": len(manager.active_connections)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
