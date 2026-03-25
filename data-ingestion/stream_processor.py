"""
Stream Processor
Consumes data from Redis Streams/Kafka, validates, and forwards to API
"""

import asyncio
import json
import redis.asyncio as redis
from datetime import datetime
from typing import Dict, Any
import structlog
import random

logger = structlog.get_logger()

class StreamProcessor:
    """Processes incoming data streams"""
    
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_url = redis_url
        self.redis: redis.Redis = None
        self.running = False
        self.consumer_group = "analytics-processors"
        self.consumer_name = f"processor-{random.randint(1000, 9999)}"
        
    async def connect(self):
        """Connect to Redis"""
        self.redis = await redis.from_url(self.redis_url, decode_responses=True)
        logger.info("Connected to Redis", url=self.redis_url)
    
    async def setup_consumer_group(self, stream_name: str):
        """Create consumer group if not exists"""
        try:
            await self.redis.xgroup_create(
                stream_name, 
                self.consumer_group, 
                id="0",  # Start from beginning
                mkstream=True
            )
            logger.info("Created consumer group", group=self.consumer_group)
        except redis.ResponseError as e:
            if "already exists" in str(e):
                logger.info("Consumer group already exists")
            else:
                raise
    
    async def process_stream(self, stream_name: str = "metrics_stream"):
        """Main processing loop"""
        await self.setup_consumer_group(stream_name)
        
        self.running = True
        logger.info("Starting stream processor", stream=stream_name)
        
        while self.running:
            try:
                # Read from stream
                messages = await self.redis.xreadgroup(
                    groupname=self.consumer_group,
                    consumername=self.consumer_name,
                    streams={stream_name: ">"},  ">" means new messages
                    count=100,
                    block=5000  # Block for 5 seconds
                )
                
                if not messages:
                    continue
                
                for stream, entries in messages:
                    for message_id, fields in entries:
                        try:
                            await self.process_message(message_id, fields)
                            # Acknowledge message
                            await self.redis.xack(stream_name, self.consumer_group, message_id)
                        except Exception as e:
                            logger.error("Failed to process message", 
                                       message_id=message_id, error=str(e))
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Stream processing error", error=str(e))
                await asyncio.sleep(1)
    
    async def process_message(self, message_id: str, fields: Dict[str, str]):
        """Process single message"""
        try:
            # Parse message
            data = {
                "id": message_id,
                "timestamp": fields.get("timestamp", datetime.utcnow().isoformat()),
                "name": fields.get("name", "unknown"),
                "value": float(fields.get("value", 0)),
                "category": fields.get("category", "general"),
                "source": fields.get("source", "unknown"),
                "metadata": json.loads(fields.get("metadata", "{}"))
            }
            
            # Validate
            if not self._validate(data):
                logger.warning("Invalid message rejected", message_id=message_id)
                return
            
            # Transform
            transformed = self._transform(data)
            
            # Publish to processed stream
            await self.redis.xadd(
                "processed_metrics",
                fields={
                    "timestamp": transformed["timestamp"],
                    "name": transformed["name"],
                    "value": str(transformed["value"]),
                    "category": transformed["category"],
                    "source": transformed["source"]
                }
            )
            
            logger.debug("Message processed", name=data["name"], value=data["value"])
            
        except Exception as e:
            logger.error("Message processing failed", error=str(e), fields=fields)
            raise
    
    def _validate(self, data: Dict[str, Any]) -> bool:
        """Validate incoming data"""
        required_fields = ["name", "value"]
        for field in required_fields:
            if field not in data:
                return False
        
        # Validate value is numeric
        try:
            float(data["value"])
        except (ValueError, TypeError):
            return False
        
        # Validate timestamp format
        try:
            datetime.fromisoformat(data["timestamp"])
        except (ValueError, TypeError):
            data["timestamp"] = datetime.utcnow().isoformat()
        
        return True
    
    def _transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Transform/normalize data"""
        return {
            "timestamp": data["timestamp"],
            "name": data["name"].lower().strip(),
            "value": round(float(data["value"]), 6),
            "category": data.get("category", "general").lower(),
            "source": data.get("source", "unknown"),
            "processed_at": datetime.utcnow().isoformat()
        }
    
    async def shutdown(self):
        """Graceful shutdown"""
        self.running = False
        if self.redis:
            await self.redis.close()
        logger.info("Stream processor shutdown complete")

# Sample data generator for testing
class DataGenerator:
    """Generates sample metrics data for testing"""
    
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_url = redis_url
        self.redis = None
        self.running = False
        
    async def connect(self):
        self.redis = await redis.from_url(self.redis_url, decode_responses=True)
    
    async def generate(self, rate: int = 1000):
        """Generate sample data at specified rate (events per second)"""
        self.running = True
        logger.info("Starting data generator", rate=rate)
        
        metric_types = [
            ("cpu_usage", "system", 0, 100),
            ("memory_usage", "system", 0, 100),
            ("disk_io", "system", 0, 10000),
            ("request_latency", "application", 10, 500),
            ("error_rate", "application", 0, 5),
            ("active_users", "business", 100, 10000)
        ]
        
        delay = 1.0 / rate if rate > 0 else 1.0
        
        while self.running:
            try:
                # Pick random metric type
                name, category, min_val, max_val = random.choice(metric_types)
                
                # Generate value with some randomness
                value = random.uniform(min_val, max_val)
                
                # Occasionally add an anomaly
                if random.random() < 0.02:  # 2% chance of anomaly
                    value = max_val * 1.5  # Spike value
                
                # Add to stream
                await self.redis.xadd(
                    "metrics_stream",
                    fields={
                        "timestamp": datetime.utcnow().isoformat(),
                        "name": name,
                        "value": str(round(value, 2)),
                        "category": category,
                        "source": "generator"
                    }
                )
                
                await asyncio.sleep(delay)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Generator error", error=str(e))
                await asyncio.sleep(1)
    
    async def shutdown(self):
        self.running = False
        if self.redis:
            await self.redis.close()

async def main():
    """Main entry point"""
    redis_url = "redis://localhost:6379"
    
    # Start stream processor
    processor = StreamProcessor(redis_url)
    await processor.connect()
    
    # Start data generator
    generator = DataGenerator(redis_url)
    await generator.connect()
    
    # Run both
    try:
        await asyncio.gather(
            processor.process_stream(),
            generator.generate(rate=1000)
        )
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        await processor.shutdown()
        await generator.shutdown()

if __name__ == "__main__":
    asyncio.run(main())
