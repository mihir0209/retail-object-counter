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
        this.sessionCounts = {};  // Track session totals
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
            case 'counter_reset':
                console.log('✅ Counter reset confirmed');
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
        
        // Update session total (NEW!)
        if (data.session_total !== undefined) {
            document.getElementById('sessionTotal').textContent = data.session_total;
        }
        
        // Update average quality score
        if (data.average_quality !== undefined) {
            const qualityPercent = Math.round(data.average_quality * 100);
            const qualityEl = document.getElementById('avgQuality');
            if (qualityEl) {
                qualityEl.textContent = `${qualityPercent}%`;
                // Color code based on quality
                if (qualityPercent >= 70) {
                    qualityEl.style.color = '#4caf50'; // Green
                } else if (qualityPercent >= 50) {
                    qualityEl.style.color = '#ff9800'; // Orange
                } else {
                    qualityEl.style.color = '#f44336'; // Red
                }
            }
        }
        
        // Update current frame class counts
        this.updateClassCounts(data.class_counts || {});
        
        // Update session counts (NEW!)
        if (data.session_counts) {
            this.updateSessionCounts(data.session_counts);
        }
        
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
            
            // Color intensity based on feature quality (if available)
            let boxColor = color;
            if (detection.feature_quality !== undefined) {
                const quality = detection.feature_quality;
                // High quality = brighter, low quality = dimmer
                if (quality < 0.5) {
                    boxColor = this.adjustColorBrightness(color, 0.6);
                }
            }
            
            // Draw bounding box
            this.ctx.strokeStyle = boxColor;
            this.ctx.lineWidth = 3;
            this.ctx.strokeRect(startX, startY, width, height);
            
            // Draw filled background for label
            this.ctx.fillStyle = boxColor;
            const labelHeight = detection.features ? 55 : 30;
            this.ctx.fillRect(startX, startY - labelHeight, width, labelHeight);
            
            // Draw label text with combined score
            this.ctx.fillStyle = 'white';
            this.ctx.font = 'bold 14px Arial';
            this.ctx.textAlign = 'left';
            
            // Main label with combined score
            const mainLabel = `${detection.class} ${(detection.combined_score * 100).toFixed(0)}%`;
            this.ctx.fillText(mainLabel, startX + 5, startY - labelHeight + 16);
            
            // Feature info (if available)
            if (detection.features && Object.keys(detection.features).length > 0) {
                this.ctx.font = '10px Arial';
                const featureText = `SIFT:${detection.features.sift_keypoints || 0} Edge:${(detection.features.edge_density || 0).toFixed(2)}`;
                this.ctx.fillText(featureText, startX + 5, startY - labelHeight + 32);
                
                // Quality indicator
                const qualityText = `Q:${(detection.feature_quality * 100).toFixed(0)}%`;
                this.ctx.fillText(qualityText, startX + 5, startY - labelHeight + 48);
            }
        });
    }
    
    adjustColorBrightness(hex, factor) {
        // Remove # if present
        hex = hex.replace('#', '');
        
        // Convert to RGB
        const r = parseInt(hex.substring(0, 2), 16);
        const g = parseInt(hex.substring(2, 4), 16);
        const b = parseInt(hex.substring(4, 6), 16);
        
        // Adjust brightness
        const newR = Math.round(r * factor);
        const newG = Math.round(g * factor);
        const newB = Math.round(b * factor);
        
        // Convert back to hex
        return `#${newR.toString(16).padStart(2, '0')}${newG.toString(16).padStart(2, '0')}${newB.toString(16).padStart(2, '0')}`;
    }

    initializeClassCounters(classes) {
        const container = document.getElementById('classCounters');
        const sessionContainer = document.getElementById('sessionCounters');
        
        container.innerHTML = '';
        sessionContainer.innerHTML = '';
        
        classes.forEach(className => {
            // Current frame counter
            const counterDiv = document.createElement('div');
            counterDiv.className = 'class-count';
            counterDiv.innerHTML = `
                <span class="class-name">${className}</span>
                <span class="class-number" id="count-${className}">0</span>
            `;
            container.appendChild(counterDiv);
            
            // Session counter
            const sessionDiv = document.createElement('div');
            sessionDiv.className = 'class-count';
            sessionDiv.style.borderLeft = '4px solid #764ba2';
            sessionDiv.innerHTML = `
                <span class="class-name">${className}</span>
                <span class="class-number" id="session-${className}" style="background: #764ba2;">0</span>
            `;
            sessionContainer.appendChild(sessionDiv);
            
            this.totalCounts[className] = 0;
            this.sessionCounts[className] = 0;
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

    updateSessionCounts(sessionCounts) {
        // Update session counts display
        Object.keys(this.totalCounts).forEach(className => {
            const sessionCount = sessionCounts[className] || 0;
            const sessionElement = document.getElementById(`session-${className}`);
            if (sessionElement) {
                sessionElement.textContent = sessionCount;
                
                // Highlight if count increased
                if (sessionCount > (this.sessionCounts[className] || 0)) {
                    sessionElement.style.animation = 'pulse 0.5s';
                    setTimeout(() => {
                        sessionElement.style.animation = '';
                    }, 500);
                }
                
                // Color based on count
                if (sessionCount > 0) {
                    sessionElement.style.backgroundColor = this.classColors[className] || '#764ba2';
                    sessionElement.style.fontWeight = 'bold';
                } else {
                    sessionElement.style.backgroundColor = '#ccc';
                    sessionElement.style.fontWeight = 'normal';
                }
            }
        });
        
        // Update local session counts
        this.sessionCounts = {...sessionCounts};
    }

    resetCounters() {
        console.log('🔄 Resetting counters...');
        
        // Reset local counts
        Object.keys(this.totalCounts).forEach(className => {
            this.totalCounts[className] = 0;
            this.sessionCounts[className] = 0;
            
            // Reset current frame display
            const countElement = document.getElementById(`count-${className}`);
            if (countElement) {
                countElement.textContent = '0';
                countElement.style.backgroundColor = '#ccc';
            }
            
            // Reset session display
            const sessionElement = document.getElementById(`session-${className}`);
            if (sessionElement) {
                sessionElement.textContent = '0';
                sessionElement.style.backgroundColor = '#ccc';
                sessionElement.style.fontWeight = 'normal';
            }
        });
        
        // Reset performance metrics
        document.getElementById('totalObjects').textContent = '0';
        document.getElementById('sessionTotal').textContent = '0';
        document.getElementById('currentFps').textContent = '0';
        document.getElementById('processingTime').textContent = '0ms';
        document.getElementById('avgQuality').textContent = '0%';
        
        // Clear canvas
        if (this.ctx) {
            this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        }
        
        // Reset frame counter
        this.frameCount = 0;
        
        // Send reset message to backend
        this.sendMessage({
            type: 'reset_counter',
            timestamp: Date.now()
        });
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