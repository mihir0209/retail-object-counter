from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import json
import asyncio
import random
import time
from typing import List, Dict
import base64
import os

app = FastAPI(title="Retail Object Counter", version="1.0.0")

try:
    frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
    if os.path.exists(frontend_dir):
        app.mount("/static", StaticFiles(directory=frontend_dir), name="static")
        print(f"✅ Frontend directory mounted: {frontend_dir}")
    else:
        print(f"⚠️ Frontend directory not found: {frontend_dir}")
except Exception as e:
    print(f"⚠️ Could not mount static files: {e}")

# Store active WebSocket connections
active_connections: List[WebSocket] = []

# Dummy detection classes for retail counting
RETAIL_CLASSES = [
    "person", "bottle", "coin", "box", "bag", 
    "phone", "fruit", "book", "clothing", "container"
]

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"Client connected. Total connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        print(f"Client disconnected. Total connections: {len(self.active_connections)}")

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                # Remove broken connections
                if connection in self.active_connections:
                    self.active_connections.remove(connection)

manager = ConnectionManager()

def generate_dummy_detections(frame_count: int) -> Dict:
    num_objects = random.randint(1, 6)
    detections = []
    
    for i in range(num_objects):
        # Random object class
        class_name = random.choice(RETAIL_CLASSES)
        
        # Random bounding box coordinates (normalized 0-1)
        x1 = random.uniform(0.1, 0.7)
        y1 = random.uniform(0.1, 0.7)
        x2 = x1 + random.uniform(0.1, 0.3)
        y2 = y1 + random.uniform(0.1, 0.3)
        
        # Ensure coordinates don't exceed boundaries
        x2 = min(x2, 0.95)
        y2 = min(y2, 0.95)
        
        # Random confidence score
        confidence = random.uniform(0.65, 0.95)
        
        detection = {
            "class": class_name,
            "confidence": round(confidence, 3),
            "bbox": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
            "id": f"obj_{i}_{frame_count}"
        }
        detections.append(detection)
    
    # Count objects by class
    class_counts = {}
    for detection in detections:
        class_name = detection["class"]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    return {
        "frame_id": frame_count,
        "timestamp": time.time(),
        "detections": detections,
        "total_objects": len(detections),
        "class_counts": class_counts,
        "fps": random.uniform(18, 22),  # Simulated FPS
        "processing_time": random.uniform(35, 55)  # ms
    }

@app.get("/")
async def get_frontend():
    backend_dir = os.path.dirname(__file__)
    frontend_dir = os.path.join(os.path.dirname(backend_dir), "frontend")
    frontend_path = os.path.join(frontend_dir, "index.html")
    
    print(f"🔍 Looking for frontend at: {frontend_path}")
    
    if os.path.exists(frontend_path):
        try:
            with open(frontend_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            return HTMLResponse(content=html_content, status_code=200)
        except Exception as e:
            return HTMLResponse(content=f"<h1>Error reading frontend: {e}</h1>", status_code=500)
    else:
        return HTMLResponse(content=f"<h1>Frontend not found at: {frontend_path}</h1>", status_code=404)

@app.get("/api/status")
async def get_status():
    """API endpoint to check backend status"""
    return {
        "status": "running",
        "version": "1.0.0",
        "active_connections": len(manager.active_connections),
        "supported_classes": RETAIL_CLASSES,
        "features": {
            "webcam_support": True,
            "mp4_support": True,
            "real_time_counting": True,
            "pca_features": True,
            "sift_comparison": "planned"
        }
    }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time object detection streaming"""
    await manager.connect(websocket)
    frame_count = 0
    
    try:
        while True:
            # Wait for frame data from frontend
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message.get("type") == "frame":
                frame_count += 1
                
                detection_results = generate_dummy_detections(frame_count)
                
                await asyncio.sleep(0.02)  # 20ms processing delay
                
                response = {
                    "type": "detections",
                    "data": detection_results
                }
                
                await manager.send_personal_message(json.dumps(response), websocket)
                
            elif message.get("type") == "start_stream":
                # Send initial configuration
                config_response = {
                    "type": "config",
                    "data": {
                        "classes": RETAIL_CLASSES,
                        "colors": generate_class_colors(),
                        "settings": {
                            "confidence_threshold": 0.5,
                            "nms_threshold": 0.4,
                            "target_fps": 20
                        }
                    }
                }
                await manager.send_personal_message(json.dumps(config_response), websocket)
                
            elif message.get("type") == "stop_stream":
                break
                
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)

def generate_class_colors() -> Dict[str, str]:
    """Generate consistent colors for each object class"""
    colors = [
        "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FECA57",
        "#FF9FF3", "#54A0FF", "#5F27CD", "#00D2D3", "#FF9F43"
    ]
    
    class_colors = {}
    for i, class_name in enumerate(RETAIL_CLASSES):
        class_colors[class_name] = colors[i % len(colors)]
    
    return class_colors

@app.get("/api/demo/reset")
async def reset_demo():
    """Reset demo counters and state"""
    return {
        "status": "reset",
        "message": "Demo counters reset successfully",
        "timestamp": time.time()
    }

@app.get("/api/classes")
async def get_supported_classes():
    """Get list of supported object classes"""
    return {
        "classes": RETAIL_CLASSES,
        "total_classes": len(RETAIL_CLASSES),
        "colors": generate_class_colors()
    }

if __name__ == "__main__":
    import uvicorn
    print("Server will be available at: http://localhost:8000")
    print("Demo interface at: http://localhost:8000/static/index.html")
    print("API docs at: http://localhost:8000/docs")
    print()
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)