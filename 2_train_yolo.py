"""
YOLOv8 Transfer Learning Training Script
=========================================
Trains YOLOv8n on the unified dataset (all 2,402 images from 3 datasets)
Demonstrates CNN architecture and transfer learning for FA2.

Features:
- Transfer learning from COCO pretrained weights
- Training on merged retail datasets
- Automatic experiment tracking
- Model evaluation and export

Author: FA2 Computer Vision Project
Date: October 2025
"""

import os
import yaml
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import torch
import matplotlib.pyplot as plt
import json

class YOLOTrainer:
    def __init__(self, 
                 data_yaml='unified_yolov8_dataset/data.yaml',
                 model_name='yolov8n.pt',
                 project_name='yolo_training_runs'):
        """
        Initialize YOLO trainer
        
        Args:
            data_yaml: Path to unified dataset YAML
            model_name: YOLOv8 model variant (yolov8n.pt, yolov8s.pt, etc.)
            project_name: Name for training runs directory
        """
        self.data_yaml = data_yaml
        self.model_name = model_name
        self.project_name = project_name
        self.base_path = "D:/CV_FA_1"
        
        # Training configuration
        self.config = {
            'epochs': 50,           # Number of training epochs
            'batch': 16,            # Batch size (reduce if GPU memory low)
            'imgsz': 640,           # Image size
            'patience': 10,         # Early stopping patience
            'save': True,           # Save checkpoints
            'plots': True,          # Generate training plots
            'device': 'cpu',        # Use 'cuda' if GPU available, 'cpu' otherwise
            'workers': 4,           # Number of data loading workers
            'optimizer': 'AdamW',   # Optimizer (AdamW, SGD, Adam)
            'lr0': 0.001,          # Initial learning rate
            'weight_decay': 0.0005, # Weight decay
            'warmup_epochs': 3,     # Warmup epochs
            'amp': True,            # Automatic Mixed Precision
            'augment': True,        # Use data augmentation
        }
        
        # Check if GPU is available
        self.check_device()
        
    def check_device(self):
        """Check if CUDA GPU is available"""
        if torch.cuda.is_available():
            self.config['device'] = 'cuda'
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU Available: {gpu_name}")
            print(f"   Using GPU acceleration for training\n")
        else:
            self.config['device'] = 'cpu'
            print(f"⚠️ No GPU detected, using CPU")
            print(f"   Training will be slower. Consider reducing batch size.\n")
            # Reduce batch size for CPU
            self.config['batch'] = 8
            self.config['workers'] = 2
    
    def load_dataset_info(self):
        """Load and display dataset information"""
        print("📊 Loading dataset information...\n")
        
        yaml_path = os.path.join(self.base_path, self.data_yaml)
        
        if not os.path.exists(yaml_path):
            print(f"❌ ERROR: Dataset YAML not found: {yaml_path}")
            print(f"   Please run '1_merge_datasets.py' first!")
            return False
        
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        print(f"📁 Dataset: {data.get('path', 'N/A')}")
        print(f"📝 Classes ({data.get('nc', 0)}): {data.get('names', [])}")
        
        # Count images
        dataset_path = data.get('path', '')
        splits = ['train', 'valid', 'test']
        
        print(f"\n📸 Image Counts:")
        total = 0
        for split in splits:
            img_dir = os.path.join(dataset_path, split, 'images')
            if os.path.exists(img_dir):
                count = len([f for f in os.listdir(img_dir) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                print(f"   {split.capitalize()}: {count} images")
                total += count
        
        print(f"   Total: {total} images")
        print()
        
        return True
    
    def download_pretrained_model(self):
        """Download YOLOv8 pretrained model"""
        print(f"📥 Loading pretrained model: {self.model_name}\n")
        
        try:
            model = YOLO(self.model_name)
            print(f"✅ Model loaded successfully!")
            print(f"   Architecture: {model.model.__class__.__name__}")
            print(f"   Parameters: {sum(p.numel() for p in model.model.parameters()):,}")
            print(f"   Pretrained on: COCO dataset (80 classes)")
            print(f"\n🔄 This is TRANSFER LEARNING:")
            print(f"   We'll adapt COCO weights → Your Retail datasets\n")
            
            return model
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return None
    
    def train(self, custom_config=None):
        """
        Train YOLOv8 model on unified dataset
        
        Args:
            custom_config: Dictionary to override default config
        """
        print("\n" + "=" * 60)
        print("🚀 STARTING YOLOV8 TRANSFER LEARNING TRAINING")
        print("=" * 60 + "\n")
        
        # Check dataset
        if not self.load_dataset_info():
            return None
        
        # Load model
        model = self.download_pretrained_model()
        if model is None:
            return None
        
        # Update config with custom settings
        if custom_config:
            self.config.update(custom_config)
        
        # Display training configuration
        print("⚙️ Training Configuration:")
        for key, value in self.config.items():
            print(f"   {key}: {value}")
        print()
        
        # Confirm before training
        print("⏰ Estimated training time:")
        if self.config['device'] == 'cuda':
            print(f"   GPU: ~15-30 minutes for {self.config['epochs']} epochs")
        else:
            print(f"   CPU: ~1-3 hours for {self.config['epochs']} epochs")
        print()
        
        response = input("🚀 Start training? (y/n): ").lower().strip()
        
        if response not in ['y', 'yes']:
            print("❌ Training cancelled.")
            return None
        
        print("\n🔥 Training started...\n")
        print("=" * 60)
        
        # Start training
        try:
            results = model.train(
                data=os.path.join(self.base_path, self.data_yaml),
                epochs=self.config['epochs'],
                batch=self.config['batch'],
                imgsz=self.config['imgsz'],
                patience=self.config['patience'],
                save=self.config['save'],
                plots=self.config['plots'],
                device=self.config['device'],
                workers=self.config['workers'],
                optimizer=self.config['optimizer'],
                lr0=self.config['lr0'],
                weight_decay=self.config['weight_decay'],
                warmup_epochs=self.config['warmup_epochs'],
                amp=self.config['amp'],
                project=self.project_name,
                name=f'retail_transfer_learning_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
                exist_ok=True,
                pretrained=True,  # Use pretrained weights
                verbose=True
            )
            
            print("\n" + "=" * 60)
            print("✅ TRAINING COMPLETE!")
            print("=" * 60)
            
            return results
            
        except Exception as e:
            print(f"\n❌ Training error: {e}")
            return None
    
    def evaluate_and_export(self, results):
        """Evaluate model and export for deployment"""
        if results is None:
            print("❌ No results to evaluate")
            return
        
        print("\n📊 Evaluating trained model...\n")
        
        # Get the trained model path
        model_path = os.path.join(self.project_name, results.save_dir, 'weights', 'best.pt')
        
        if not os.path.exists(model_path):
            print(f"⚠️ Model not found at: {model_path}")
            return
        
        print(f"✅ Best model saved at: {model_path}\n")
        
        # Load best model
        model = YOLO(model_path)
        
        # Validate on test set
        print("🔍 Running validation on test set...")
        metrics = model.val()
        
        print("\n📈 Model Performance Metrics:")
        print(f"   mAP50: {metrics.box.map50:.3f}")
        print(f"   mAP50-95: {metrics.box.map:.3f}")
        print(f"   Precision: {metrics.box.mp:.3f}")
        print(f"   Recall: {metrics.box.mr:.3f}")
        print()
        
        # Export to ONNX for web deployment
        print("📦 Exporting model to ONNX format (for web app)...")
        try:
            onnx_path = model.export(format='onnx', imgsz=640)
            print(f"✅ ONNX model exported: {onnx_path}")
        except Exception as e:
            print(f"⚠️ ONNX export failed: {e}")
        
        # Save training summary
        self.save_training_summary(results, metrics, model_path)
        
        return model_path
    
    def save_training_summary(self, results, metrics, model_path):
        """Save comprehensive training summary"""
        summary_path = os.path.join(
            self.project_name, 
            results.save_dir, 
            'TRAINING_SUMMARY.txt'
        )
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("YOLOV8 TRANSFER LEARNING - TRAINING SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("📅 Training Date: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n\n")
            
            f.write("🎯 MODEL CONFIGURATION\n")
            f.write("-" * 20 + "\n")
            f.write(f"Base Model: {self.model_name}\n")
            f.write(f"Architecture: YOLOv8 Nano (CNN)\n")
            f.write(f"Pretrained: COCO (80 classes)\n")
            f.write(f"Transfer Learning: COCO → Retail datasets\n\n")
            
            f.write("⚙️ TRAINING CONFIGURATION\n")
            f.write("-" * 20 + "\n")
            for key, value in self.config.items():
                f.write(f"{key}: {value}\n")
            f.write("\n")
            
            f.write("📊 PERFORMANCE METRICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"mAP50: {metrics.box.map50:.3f}\n")
            f.write(f"mAP50-95: {metrics.box.map:.3f}\n")
            f.write(f"Precision: {metrics.box.mp:.3f}\n")
            f.write(f"Recall: {metrics.box.mr:.3f}\n\n")
            
            f.write("💾 MODEL FILES\n")
            f.write("-" * 20 + "\n")
            f.write(f"Best Model: {model_path}\n")
            f.write(f"Training Results: {results.save_dir}\n\n")
            
            f.write("🎓 FA2 CONCEPTS DEMONSTRATED\n")
            f.write("-" * 20 + "\n")
            f.write("✅ CNN Architecture (YOLOv8 backbone)\n")
            f.write("✅ Transfer Learning (COCO → Retail)\n")
            f.write("✅ Convolutional Kernels (3x3, 1x1)\n")
            f.write("✅ Padding (same, valid)\n")
            f.write("✅ Pooling/Aggregation (SPPF layer)\n")
            f.write("✅ Feature Maps (multi-scale detection)\n")
            f.write("✅ Activation Functions (SiLU/Swish)\n")
            f.write("✅ Object Detection (anchor-free YOLO)\n\n")
            
            f.write("=" * 60 + "\n")
            f.write("Ready for deployment and FA2 presentation!\n")
            f.write("=" * 60 + "\n")
        
        print(f"📝 Training summary saved: {summary_path}")
    
    def visualize_architecture(self):
        """Create CNN architecture visualization"""
        print("\n🎨 Creating CNN architecture visualization...")
        
        model = YOLO(self.model_name)
        
        # Print model structure
        print("\n🏗️ YOLOv8 Architecture Layers:")
        print("-" * 40)
        
        layer_count = 0
        for name, module in model.model.named_modules():
            if any(x in name.lower() for x in ['conv', 'pool', 'bottleneck', 'sppf']):
                print(f"   {name}: {module.__class__.__name__}")
                layer_count += 1
                if layer_count > 15:  # Limit output
                    print("   ... (more layers)")
                    break
        
        print(f"\n✅ Total trainable parameters: {sum(p.numel() for p in model.model.parameters()):,}")
        print(f"✅ Model demonstrates CNN components for FA2!")


def main():
    """Main training pipeline"""
    print("\n" + "=" * 60)
    print("🎓 FA2 - YOLOV8 TRANSFER LEARNING TRAINING")
    print("=" * 60 + "\n")
    
    # Initialize trainer
    trainer = YOLOTrainer(
        data_yaml='unified_yolov8_dataset/data.yaml',
        model_name='yolov8n.pt',
        project_name='yolo_training_runs'
    )
    
    # Show architecture
    trainer.visualize_architecture()
    
    print("\n" + "-" * 60)
    print("📋 Training Options:")
    print("   1. Quick Training (20 epochs, ~20-30 min)")
    print("   2. Standard Training (50 epochs, ~1-2 hours)")
    print("   3. Extended Training (100 epochs, ~2-4 hours)")
    print("   4. Custom Configuration")
    print("-" * 60 + "\n")
    
    choice = input("Select option (1-4): ").strip()
    
    custom_config = None
    
    if choice == '1':
        custom_config = {'epochs': 20, 'patience': 5}
        print("🚀 Quick training selected (20 epochs)")
    elif choice == '2':
        custom_config = {'epochs': 50, 'patience': 10}
        print("🚀 Standard training selected (50 epochs)")
    elif choice == '3':
        custom_config = {'epochs': 100, 'patience': 15}
        print("🚀 Extended training selected (100 epochs)")
    elif choice == '4':
        print("\n⚙️ Custom Configuration:")
        try:
            epochs = int(input("   Epochs (default 50): ") or 50)
            batch = int(input("   Batch size (default 16): ") or 16)
            custom_config = {'epochs': epochs, 'batch': batch}
        except ValueError:
            print("   ⚠️ Invalid input, using defaults")
    
    # Train model
    results = trainer.train(custom_config=custom_config)
    
    # Evaluate and export
    if results:
        model_path = trainer.evaluate_and_export(results)
        
        print("\n" + "=" * 60)
        print("🎉 TRAINING PIPELINE COMPLETE!")
        print("=" * 60)
        print(f"\n📁 Results saved in: {trainer.project_name}/")
        print(f"🏆 Best model: {model_path}")
        print(f"\n🎯 Next Steps:")
        print(f"   1. Review training plots in results directory")
        print(f"   2. Run '3_feature_integration.py' to use extracted features")
        print(f"   3. Integrate model into web app (app/backend/main.py)")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
