class RetailObjectCounter {
    constructor() {
        this.ws = null;
        this.video = null;
        this.canvas = null;
        this.ctx = null;
        this.isStreaming = false;
        this.currentStream = null;
        this.classColors = {};
        this.totalCounts = {};
        this.frameCount = 0;
        this.lastFrameTime = null;
        this.fpsFrames = 0;
        
        this.init();
    }

    init() {
        console.log('🚀 Initializing Retail Object Counter...');
        
        // Get DOM elements
        this.video = document.getElementById('videoElement');
        this.canvas = document.getElementById('canvas');
        this.ctx = this.canvas.getContext('2d');
        
        // Setup event listeners
        this.setupEventListeners();
        
        // Connect to WebSocket
        this.connectWebSocket();
        
        // Initialize counters
        this.resetCounters();
    }

    setupEventListeners() {
        // Webcam controls
        document.getElementById('startWebcam').addEventListener('click', () => {
            this.startWebcam();
        });
        
        document.getElementById('stopStream').addEventListener('click', () => {
            this.stopStream();
        });
        
        document.getElementById('resetCounter').addEventListener('click', () => {
            this.resetCounters();
        });
        
        // Video file upload
        document.getElementById('videoFile').addEventListener('change', (e) => {
            this.handleVideoUpload(e);
        });
        
        // Video events
        this.video.addEventListener('loadedmetadata', () => {
            this.setupCanvas();
        });
        
        this.video.addEventListener('play', () => {
            if (!this.isStreaming) {
                this.startDetectionLoop();
            }
        });
    }

    connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        
        console.log('🔌 Connecting to WebSocket:', wsUrl);
        
        this.ws = new WebSocket(wsUrl);
        
        this.ws.onopen = () => {
            console.log('✅ WebSocket connected');
            this.updateConnectionStatus(true);
            
            // Request initial configuration
            this.sendMessage({
                type: 'start_stream',
                timestamp: Date.now()
            });
        };
        
        this.ws.onmessage = (event) => {
            this.handleWebSocketMessage(JSON.parse(event.data));
        };
        
        this.ws.onclose = () => {
            console.log('❌ WebSocket disconnected');
            this.updateConnectionStatus(false);
            
            // Attempt to reconnect after 3 seconds
            setTimeout(() => {
                if (!this.ws || this.ws.readyState === WebSocket.CLOSED) {
                    this.connectWebSocket();
                }
            }, 3000);
        };
        
        this.ws.onerror = (error) => {
            console.error('🚨 WebSocket error:', error);
            this.updateConnectionStatus(false);
        };
    }

    updateConnectionStatus(connected) {
        const statusEl = document.getElementById('connectionStatus');
        if (connected) {
            statusEl.className = 'connection-status connected';
            statusEl.innerHTML = '🟢 Connected to detection server';
        } else {
            statusEl.className = 'connection-status disconnected';
            statusEl.innerHTML = '🔴 Disconnected from server - Attempting to reconnect...';
        }
    }

    sendMessage(message) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify(message));
        } else {
            console.warn('⚠️ WebSocket not connected, message not sent');
        }
    }

    handleWebSocketMessage(message) {
        switch (message.type) {
            case 'config':
                this.handleConfigMessage(message.data);
                break;
            case 'detections':
                this.handleDetectionMessage(message.data);
                break;
            default:
                console.log('📨 Unknown message type:', message.type);
        }
    }

    handleConfigMessage(config) {
        console.log('⚙️ Received configuration:', config);
        this.classColors = config.colors || {};
        this.initializeClassCounters(config.classes || []);
    }

    handleDetectionMessage(data) {
        // Calculate FPS
        const now = Date.now();
        if (!this.lastFrameTime) {
            this.lastFrameTime = now;
            this.fpsFrames = 0;
        }
        
        this.fpsFrames++;
        const elapsed = (now - this.lastFrameTime) / 1000;
        
        if (elapsed >= 1.0) {
            const fps = this.fpsFrames / elapsed;
            document.getElementById('currentFps').textContent = Math.round(fps);
            this.lastFrameTime = now;
            this.fpsFrames = 0;
        }
        
        // Update performance metrics
        document.getElementById('processingTime').textContent = `${Math.round(data.processing_time || 0)}ms`;
        document.getElementById('totalObjects').textContent = data.total_objects || 0;
        
        // Update class counts
        this.updateClassCounts(data.class_counts || {});
        
        // Draw detections on canvas
        this.drawDetections(data.detections || []);
    }

    async startWebcam() {
        try {
            console.log('📷 Starting webcam...');
            
            const constraints = {
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'environment' // Use back camera on mobile
                },
                audio: false
            };
            
            this.currentStream = await navigator.mediaDevices.getUserMedia(constraints);
            this.video.srcObject = this.currentStream;
            
            document.getElementById('startWebcam').disabled = true;
            document.getElementById('stopStream').disabled = false;
            
            console.log('✅ Webcam started successfully');
            
        } catch (error) {
            console.error('❌ Error accessing webcam:', error);
            alert('Could not access webcam. Please check permissions and try again.');
        }
    }

    handleVideoUpload(event) {
        const file = event.target.files[0];
        if (file) {
            console.log('📹 Loading video file:', file.name);
            
            const url = URL.createObjectURL(file);
            this.video.src = url;
            this.video.load();
            
            // Enable controls
            document.getElementById('startWebcam').disabled = true;
            document.getElementById('stopStream').disabled = false;
        }
    }

    setupCanvas() {
        // Match canvas size to video size
        this.canvas.width = this.video.videoWidth || this.video.clientWidth;
        this.canvas.height = this.video.videoHeight || this.video.clientHeight;
        
        // Scale canvas to match video display size
        const videoRect = this.video.getBoundingClientRect();
        this.canvas.style.width = this.video.clientWidth + 'px';
        this.canvas.style.height = this.video.clientHeight + 'px';
        
        console.log('🎨 Canvas setup:', this.canvas.width, 'x', this.canvas.height);
    }

    startDetectionLoop() {
        if (this.isStreaming) return;
        
        this.isStreaming = true;
        console.log('🔄 Starting detection loop...');
        
        const detectFrame = () => {
            if (!this.isStreaming || this.video.paused || this.video.ended) {
                this.isStreaming = false;
                return;
            }
            
            this.frameCount++;
            
            // Capture current video frame to canvas
            this.ctx.drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
            
            // Convert canvas to base64 JPEG
            const frameData = this.canvas.toDataURL('image/jpeg', 0.8);
            
            // Send frame to backend for detection
            this.sendMessage({
                type: 'frame',
                data: frameData,
                frame_id: this.frameCount,
                timestamp: Date.now(),
                width: this.canvas.width,
                height: this.canvas.height
            });
            setTimeout(() => {
                requestAnimationFrame(detectFrame);
            }, 60);  // ~10 FPS (reduced from 66ms/15fps to 100ms/10fps)
        };

        detectFrame();
    }

    stopStream() {
        console.log('⏹️ Stopping stream...');
        
        this.isStreaming = false;
        
        // Stop webcam stream
        if (this.currentStream) {
            this.currentStream.getTracks().forEach(track => track.stop());
            this.currentStream = null;
        }
        
        // Stop video playback
        this.video.pause();
        this.video.srcObject = null;
        this.video.src = '';
        
        // Clear canvas completely (this fixes the lingering bounding boxes issue)
        if (this.canvas && this.ctx) {
            this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        }
        
        // Reset counters to clear the UI
        this.resetCounters();
        
        // Reset UI
        document.getElementById('startWebcam').disabled = false;
        document.getElementById('stopStream').disabled = true;
        document.getElementById('videoFile').value = '';
        
        // Send stop message
        this.sendMessage({
            type: 'stop_stream',
            timestamp: Date.now()
        });
    }

    drawDetections(detections) {
        // Clear previous drawings (important for clean display)
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        
        if (!detections || detections.length === 0) {
            // If no detections, ensure canvas is completely clear
            return;
        }
        
        const scaleX = this.canvas.width;
        const scaleY = this.canvas.height;
        
        detections.forEach(detection => {
            const [x1, y1, x2, y2] = detection.bbox;
            
            // Scale coordinates to canvas size
            const startX = x1 * scaleX;
            const startY = y1 * scaleY;
            const width = (x2 - x1) * scaleX;
            const height = (y2 - y1) * scaleY;
            
            // Get class color
            const color = this.classColors[detection.class] || '#FF6B6B';
            
            // Draw bounding box
            this.ctx.strokeStyle = color;
            this.ctx.lineWidth = 3;
            this.ctx.strokeRect(startX, startY, width, height);
            
            // Draw filled background for label
            this.ctx.fillStyle = color;
            this.ctx.fillRect(startX, startY - 30, width, 30);
            
            // Draw label text
            this.ctx.fillStyle = 'white';
            this.ctx.font = 'bold 16px Arial';
            this.ctx.textAlign = 'left';
            this.ctx.fillText(
                `${detection.class} ${(detection.confidence * 100).toFixed(1)}%`,
                startX + 5,
                startY - 8
            );
        });
    }

    initializeClassCounters(classes) {
        const container = document.getElementById('classCounters');
        container.innerHTML = '';
        
        classes.forEach(className => {
            const counterDiv = document.createElement('div');
            counterDiv.className = 'class-count';
            counterDiv.innerHTML = `
                <span class="class-name">${className}</span>
                <span class="class-number" id="count-${className}">0</span>
            `;
            container.appendChild(counterDiv);
            
            this.totalCounts[className] = 0;
        });
    }

    updateClassCounts(classCounts) {
        // Update current frame counts
        Object.keys(this.totalCounts).forEach(className => {
            const currentCount = classCounts[className] || 0;
            const countElement = document.getElementById(`count-${className}`);
            if (countElement) {
                countElement.textContent = currentCount;
                
                // Add visual feedback for changes
                if (currentCount > 0) {
                    countElement.style.backgroundColor = this.classColors[className] || '#667eea';
                } else {
                    countElement.style.backgroundColor = '#ccc';
                }
            }
        });
    }

    resetCounters() {
        console.log('Resetting counters...');
        
        // Reset local counts
        Object.keys(this.totalCounts).forEach(className => {
            this.totalCounts[className] = 0;
            const countElement = document.getElementById(`count-${className}`);
            if (countElement) {
                countElement.textContent = '0';
                countElement.style.backgroundColor = '#ccc';
            }
        });
        
        // Reset performance metrics
        document.getElementById('totalObjects').textContent = '0';
        document.getElementById('currentFps').textContent = '0';
        document.getElementById('processingTime').textContent = '0ms';
        
        // Clear canvas
        if (this.ctx) {
            this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        }
        
        // Reset frame counter
        this.frameCount = 0;
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    console.log('📱 DOM loaded, starting application...');
    window.retailCounter = new RetailObjectCounter();
});

// Handle page visibility changes
document.addEventListener('visibilitychange', () => {
    if (document.hidden && window.retailCounter) {
        // Pause processing when page is hidden
        console.log('Page hidden, pausing detection...');
    } else if (window.retailCounter) {
        // Resume processing when page becomes visible
        console.log('Page visible, resuming detection...');
    }
});