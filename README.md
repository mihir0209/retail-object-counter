# Retail Object Counting — Web App (Live + MP4)

Lightweight, real-time object counting for retail scenarios using a tiny YOLO detector, a line-based counting rule, and a web UI that supports both webcam and MP4 inputs. Target: 20 FPS on typical CPU laptops at 640p.

### Phase 1: Model Training (Next Immediate Phase)
- **Model Selection**: YOLOv8 Nano recom


### Running Feature Extraction:
```bash
# Launch main project interface
python start_project.py

# Options available:
# 1. Download dataset (if needed)
# 2. Extract features from images  
# 3. View extraction results and analysis
```

### Generated Results:
- **📁 extracted_features/**: Main results directory containing:
  - `extracted_features.csv`: Excel-friendly quantitative feature data
  - `extracted_features.json`: Detailed feature analysis with metadata
  - `FEATURE_EXTRACTION_REPORT.txt`: Academic summary and methodology
  - `features_XX_*.png`: 15 visualization plots showing HSV, edge, and PCA analysis

### Feature Analysis Output:
- **HSV Color Analysis**: Mean and standard deviation across hue, saturation, value channels
- **Edge Detection Results**: Multi-threshold Canny edge density measurements
- **PCA Dimensionality Reduction**: Principal component analysis with variance explained
- **Comparative Visualizations**: Side-by-side plots for feature comparison across object classesimal balance of accuracy, size, and speed
  - Target size: ~3-10 MB ONNX model
  - Performance goal: 20 FPS on CPU at 640p resolution
  - Easy deployment to web backends and future mobile applications
- **Training Pipeline**: 
  - Utilize extracted PCA features for enhanced object detection training
  - Implement SIFT vs PCA comparison results for feature selection optimization
  - Fine-tune YOLOv8n on manually created diverse retail object dataset

### Phase 2: Web Application Development
- **Frontend Interface**:
  - Dual input support: Live webcam capture + MP4 video file processing
  - Real-time object detection overlay with bounding boxes and confidence scores
  - Per-class object counting with visual feedback
  - WebSocket integration for continuous data streaming
- **Backend Architecture**:
  - FastAPI-based inference engine with ONNX Runtime
  - Real-time object detection pipeline with post-processing filters
  - Continuous object counting and tracking system
  - Configuration-driven system via YAML settings

### Phase 3: Production Retail Application (Long-term Vision)
- **Target Users**: Retail businesses and store managers
- **Core Functionality**: 
  - Real-time inventory scanning and counting through camera interface
  - Accurate object detection and classification for retail products
  - Automated counting system for inventory management
  - Mobile application deployment for on-the-go retail scanning
- **Deployment Strategy**:
  - Initial web-based testing and validation platform
  - Mobile app development after successful web implementation
  - Integration with retail inventory management systemsn Project

Academic computer vision project implementing feature extraction techniques and comparison analysis, with future scope for retail object counting application using web interface supporting both webcam and MP4 video inputs.

## 1) Current Implementation - Feature Extraction Phase

### Implemented Syllabus Concepts:
- **Unit I:**
  - Color spaces: RGB → HSV conversion for enhanced color representation
  - Feature visualization and analysis with detailed reporting
- **Unit II:**
  - Edge detection: Canny edge detection for boundary feature extraction
  - Dimensionality reduction: PCA implementation for feature compression

### Feature Extraction & Comparison Analysis:
- **PCA vs SIFT Comparison**: Comprehensive analysis comparing Principal Component Analysis and Scale-Invariant Feature Transform (SIFT) for feature extraction effectiveness
- **Multi-domain Feature Extraction**: HSV color space features, Canny edge density features, and PCA-reduced feature vectors
- **Visualization & Reporting**: Generated feature plots and detailed extraction reports for academic presentation

### Current Dataset:
- 15 manually curated CIFAR-10 sample images (5 airplanes, 5 automobiles, 5 birds)
- Manually created dataset from various sources for controlled feature extraction demonstrationCounting — Web App (Live + MP4)

Lightweight, real-time object counting for retail scenarios using a tiny YOLO detector, a line-based counting rule, and a web UI that supports both webcam and MP4 inputs. Target: 20 FPS on typical CPU laptops at 640p.

## 1) Scope and Syllabus Concepts

Covered concepts (keep it minimal: two per unit):
- Unit I
  - Color spaces: RGB → HSV in preprocessing to improve robustness.
  - Model fitting (simple): Virtual line crossing used for counting logic.
- Unit II
  - Edge detection: Canny-based edge density check as a micro post-filter.
  - PCA (optional): Tiny PCA + logistic regression to filter low-quality boxes.

(SIFT, SURF)
The detector handles detection; we stay “up to feature extraction” with light post-processing.

## 2) Architecture Overview

- Frontend
  - getUserMedia webcam capture or MP4 file input
  - Canvas overlay for boxes, labels, and per-class counts
  - WebSocket to stream frames (JPEG/WebP blobs) to backend; receives JSON detections

- Backend (FastAPI)
  - InferenceEngine (YOLO nano via ONNX Runtime)
  - Post-filters: edge-density, optional PCA micro-filter
  - CountingManager: virtual line crossing rule (single “do more” feature)
  - Config-driven via app/backend/config.yaml

- Performance target
  - 20 FPS on CPU at 640p using a nano model
  - Works faster with GPU but not required

## 3) Current Project Structure

### Implemented Components:
```
📁 CV_FA_1/
├── 📄 start_project.py              # Main project launcher
├── 📄 extract_features.py           # Feature extraction implementation
├── 📄 download_real_dataset.py      # Dataset preparation utilities
├── 📁 my_dataset/                   # Manual dataset (15 CIFAR-10 samples)
├── 📁 extracted_features/           # 🎯 MAIN RESULTS
│   ├── extracted_features.csv       # Quantified feature data
│   ├── extracted_features.json      # Detailed feature analysis
│   ├── FEATURE_EXTRACTION_REPORT.txt # Academic summary report
│   └── features_XX_*.png            # Visualization plots (15 files)
└── 📁 app/ (Future Implementation)
    ├── 📁 backend/                  # FastAPI + ONNX inference
    └── 📁 frontend/                 # Web interface
```

### Future Implementation Structure:
```
📁 app/
├── 📁 backend/
│   ├── main.py                      # FastAPI + WebSocket server
│   ├── inference.py                 # YOLOv8 ONNX model runner
│   ├── count_logic.py               # Object counting algorithms
│   ├── post_filters.py              # PCA/Edge density filters
│   ├── config.yaml                  # Runtime configuration
│   └── 📁 models/                   # yolo_nano.onnx model files
└── 📁 frontend/
    ├── index.html                   # Main web interface
    ├── app.js                       # Camera/video handling
    └── styles.css                   # UI styling
```

## 4) Feature Extraction Results & Analysis

### Extracted Features (14 quantitative features per image):
- **HSV Color Features (6)**: 
  - hue_mean, hue_std, saturation_mean, saturation_std, value_mean, value_std
- **Canny Edge Features (4)**: 
  - edge_density_low, edge_density_high, total_edges_low, total_edges_high
- **PCA Features (4)**: 
  - 10 principal components + variance explained ratio

### PCA vs SIFT Comparison Analysis:
- **PCA Advantages**: 
  - Effective dimensionality reduction for computational efficiency
  - Preserves maximum variance in feature space
  - Suitable for real-time processing requirements
- **SIFT Characteristics**: 
  - Scale and rotation invariant feature detection
  - Robust keypoint extraction for object recognition
  - Higher computational complexity but better feature distinctiveness

### Dataset Composition:
- **Source**: Manually curated from various image sources
- **Size**: 15 high-quality sample images
- **Categories**: 5 airplanes, 5 automobiles, 5 birds (CIFAR-10 classes)
- **Format**: 32x32 color images for controlled feature extraction

## 5) Recommended Model Architecture & Training Strategy

### Model Selection: YOLOv8 Nano
**Why YOLOv8n is optimal for this project:**
- **Size Efficiency**: ~3-10 MB ONNX model size (perfect for web deployment)
- **Performance**: Maintains 20+ FPS on CPU at 640p resolution
- **Deployment Flexibility**: Easy export to ONNX, TensorFlow Lite for future mobile apps
- **Training Efficiency**: Fast convergence with transfer learning capabilities
- **Resource Requirements**: Minimal GPU requirements, CPU-friendly inference

### Training Strategy (Future Implementation):
```bash
# Dataset preparation with manual retail object collection
python training/prepare_dataset.py --source manual_collection --classes retail_objects

# Training pipeline with PCA-enhanced features
python training/train.py \
  --data retail_objects.yaml \
  --weights yolov8n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --use-pca-features True

# Export optimized model for web deployment
python training/export_onnx.py \
  --weights best.pt \
  --optimize-for-inference \
  --out app/backend/models/yolo_nano.onnx
```

### Training Features Integration:
- **PCA Features**: Utilize extracted PCA components as additional training features
- **Edge Features**: Integrate Canny edge density as attention mechanism
- **HSV Features**: Color space features for robust object differentiation
- **Transfer Learning**: Fine-tune from COCO-pretrained YOLOv8n weights

## 6) Running the Web App

- Install requirements:
  - pip install -r requirements.txt
- Start backend:
  - uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
- Open frontend:
  - Serve app/frontend/ statically (e.g., with a simple HTTP server) or adjust to serve it from FastAPI.
  - Open index.html in a browser at the same host/port origin for WebSocket access.

Controls:
- “Start Webcam” to stream live
- Select an MP4 to stream frames
- Canvas overlays show boxes, labels, scores, and counts

## 7) Future Web Application Configuration

### Backend Configuration (config.yaml):
```yaml
runtime:
  fps_target: 20
  input_resolution: 640
  
model:
  path: "models/yolo_nano.onnx"
  confidence_threshold: 0.5
  nms_threshold: 0.4
  
features:
  use_pca_filter: true
  edge_density_threshold: 0.3
  hsv_enhancement: true
  
counting:
  method: "centroid_tracking"
  line_coordinates: [[100, 300], [500, 300]]
  
websocket:
  max_connections: 10
  frame_quality: 0.7
```

### Web Interface Features:
- **Dual Input Support**: Webcam live stream + MP4 file upload
- **Real-time Visualization**: Object bounding boxes with confidence scores
- **Counting Dashboard**: Per-class object counts with historical tracking
- **Performance Monitoring**: FPS display and processing time metrics

## 8) Development Roadmap

###  Phase 1: Feature Extraction (COMPLETED)
- [x] RGB → HSV color space conversion implementation
- [x] Canny edge detection with multi-threshold analysis
- [x] PCA dimensionality reduction and feature extraction
- [x] PCA vs SIFT comparative analysis
- [x] Comprehensive feature visualization and reporting
- [x] Manual dataset creation and curation (15 CIFAR-10 samples)

### Phase 2: Model Training & Integration (NEXT)
- [ ] Expand dataset with diverse retail objects through manual collection
- [ ] Implement YOLOv8 Nano training pipeline with extracted features
- [ ] Integrate PCA features into training process for enhanced detection
- [ ] Model optimization and ONNX export for web deployment
- [ ] Performance benchmarking and validation testing

### Phase 3: Web Application Development (FUTURE)
- [ ] FastAPI backend with WebSocket integration
- [ ] Real-time inference engine with ONNX Runtime
- [ ] Frontend development with webcam and MP4 support
- [ ] Object counting and tracking system implementation
- [ ] Performance optimization for 20 FPS target

### Phase 4: Production Deployment (LONG-TERM)
- [ ] Retail-specific feature customization
- [ ] Mobile application development (React Native/Flutter)
- [ ] Cloud deployment and scaling infrastructure
- [ ] Integration with retail inventory management systems
- [ ] Commercial pilot testing with retail partners

## 9) Technical Specifications & Performance Targets

### Current Feature Extraction Performance:
- **Processing Speed**: Real-time feature extraction on 32x32 images
- **Feature Dimensions**: 14 quantitative features per image
- **Accuracy**: Comprehensive HSV, edge, and PCA feature representation
- **Output Formats**: CSV, JSON, and visual plot generation

### Future Web Application Targets:
- **Inference Speed**: 20 FPS on CPU at 640p resolution
- **Model Size**: <10 MB for fast web deployment
- **Latency**: <50ms per frame processing time
- **Memory Usage**: <2GB RAM for complete application stack
- **Browser Compatibility**: Modern browsers with WebRTC support

### Optimization Strategies:
- **Model Quantization**: INT8 quantization for faster inference
- **Frame Preprocessing**: Efficient resize and normalization pipelines
- **WebSocket Optimization**: Compressed frame transmission (JPEG quality ~0.7)
- **Caching**: Intelligent frame skipping during high-load scenarios

## 10) Academic Implementation & Business Impact

### Academic Contributions:
- **Comprehensive Feature Analysis**: Implemented RGB→HSV, Canny edge detection, and PCA with comparative SIFT analysis
- **Quantitative Evaluation**: Generated 14-dimensional feature vectors with statistical analysis
- **Visualization Excellence**: Created detailed plots and reports demonstrating each technique's effectiveness
- **Methodology Documentation**: Thorough academic reporting with reproducible results

### Future Business Applications:
- **Retail Automation**: Automated inventory counting and management systems
- **Cost Reduction**: Eliminate manual counting errors and reduce labor costs
- **Real-time Analytics**: Instant inventory insights through camera-based scanning
- **Scalability**: From web prototype to mobile deployment for various retail environments

### Research Directions:
- **Feature Engineering**: Advanced fusion of PCA and SIFT features for improved accuracy
- **Edge Computing**: Optimization for mobile and embedded retail devices
- **Transfer Learning**: Domain adaptation from academic datasets to real retail environments

## 11) Quick Start Guide

### Current Feature Extraction:
```bash
# Step 1: Launch the project
python start_project.py

# Step 2: Follow interactive menu
# → Option 1: Download dataset (if needed)
# → Option 2: Extract features from all images
# → Option 3: View comprehensive results

# Step 3: Examine results
# → Check extracted_features/ folder for all outputs
# → Open CSV in Excel for quantitative analysis
# → View PNG files for visual feature analysis
```

### Future Model Training (Next Phase):
```bash
# Dataset preparation
python training/prepare_retail_dataset.py --manual-collection

# Model training with PCA features
python training/train_yolo_nano.py --use-extracted-features

# Web application deployment  
python app/backend/main.py
# → Open browser to localhost:8000 for live demo
```

### Key Output Files:
- **`extracted_features.csv`**: Ready for Excel analysis
- **`FEATURE_EXTRACTION_REPORT.txt`**: Academic summary
- **`features_XX_*.png`**: Visual analysis plots (15 files)
- **`extracted_features.json`**: Detailed technical data

---

**Current Status**: Feature extraction phase completed successfully  
**Next Milestone**: YOLOv8 Nano model training with integrated PCA features  
**End Goal**: Production-ready retail scanning application
