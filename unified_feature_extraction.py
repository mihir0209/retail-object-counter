"""
Unified Dataset Feature Extraction Pipeline
Processes YOLOv8 datasets for PCA vs SIFT comparison analysis
Extends the existing feature extraction to handle multiple dataset folders
"""

import os
import cv2
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import yaml
from pathlib import Path
import time
from tqdm import tqdm

class UnifiedDatasetProcessor:
    def __init__(self, base_path="D:/CV_FA_1"):
        self.base_path = base_path
        self.datasets = {
            'Supermarket.v1i.yolov8': [],
            'retail.v1i.yolov8': [], 
            'people.v1i.yolov8': []
        }
        self.all_features = []
        self.class_mapping = {}
        self.feature_columns = [
            'hue_mean', 'hue_std', 'saturation_mean', 'saturation_std', 
            'value_mean', 'value_std', 'edge_density_low', 'edge_density_high',
            'total_edges_low', 'total_edges_high'
        ]
        
    def load_dataset_info(self):
        """Load class information from each dataset's data.yaml"""
        print("📊 Loading dataset information...")
        
        for dataset_name in self.datasets.keys():
            dataset_path = os.path.join(self.base_path, dataset_name)
            yaml_path = os.path.join(dataset_path, 'data.yaml')
            
            if os.path.exists(yaml_path):
                with open(yaml_path, 'r') as file:
                    data = yaml.safe_load(file)
                    classes = data.get('names', [])
                    
                    print(f"  🏪 {dataset_name}: {len(classes)} classes")
                    for i, class_name in enumerate(classes):
                        print(f"    {i}: {class_name}")
                    
                    self.class_mapping[dataset_name] = classes
        
        return self.class_mapping
    
    def collect_images_from_datasets(self):
        """Collect all images from the three YOLOv8 datasets"""
        print("\n📁 Collecting images from datasets...")
        
        total_images = 0
        
        for dataset_name in self.datasets.keys():
            dataset_path = os.path.join(self.base_path, dataset_name)
            train_images_path = os.path.join(dataset_path, 'train', 'images')
            
            if os.path.exists(train_images_path):
                image_files = [f for f in os.listdir(train_images_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                for img_file in image_files:
                    img_path = os.path.join(train_images_path, img_file)
                    self.datasets[dataset_name].append({
                        'path': img_path,
                        'filename': img_file,
                        'dataset': dataset_name,
                        'relative_path': f"{dataset_name}/train/images/{img_file}"
                    })
                
                print(f"  🖼️  {dataset_name}: {len(image_files)} images")
                total_images += len(image_files)
        
        print(f"\n✅ Total images collected: {total_images}")
        return total_images
    
    def extract_hsv_features(self, image):
        """Extract HSV color space features"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Calculate mean and std for each channel
        hue_mean = np.mean(hsv[:, :, 0])
        hue_std = np.std(hsv[:, :, 0])
        saturation_mean = np.mean(hsv[:, :, 1])
        saturation_std = np.std(hsv[:, :, 1])
        value_mean = np.mean(hsv[:, :, 2])
        value_std = np.std(hsv[:, :, 2])
        
        return [hue_mean, hue_std, saturation_mean, saturation_std, value_mean, value_std]
    
    def extract_edge_features(self, image):
        """Extract Canny edge detection features with multiple thresholds"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Canny edge detection with low thresholds
        edges_low = cv2.Canny(gray, 50, 100)
        edge_density_low = np.sum(edges_low > 0) / (edges_low.shape[0] * edges_low.shape[1])
        total_edges_low = np.sum(edges_low > 0)
        
        # Canny edge detection with high thresholds
        edges_high = cv2.Canny(gray, 100, 200)
        edge_density_high = np.sum(edges_high > 0) / (edges_high.shape[0] * edges_high.shape[1])
        total_edges_high = np.sum(edges_high > 0)
        
        return [edge_density_low, edge_density_high, total_edges_low, total_edges_high]
    
    def extract_sift_features(self, image, max_keypoints=100):
        """Extract SIFT features and descriptors"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Create SIFT detector
        sift = cv2.SIFT_create()
        
        # Detect keypoints and compute descriptors
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        
        if descriptors is not None and len(descriptors) > 0:
            # Limit number of keypoints for consistency
            if len(descriptors) > max_keypoints:
                descriptors = descriptors[:max_keypoints]
            
            # Calculate statistical features from SIFT descriptors
            sift_features = {
                'keypoint_count': len(keypoints),
                'descriptor_mean': np.mean(descriptors),
                'descriptor_std': np.std(descriptors),
                'descriptor_max': np.max(descriptors),
                'descriptor_min': np.min(descriptors),
                'response_mean': np.mean([kp.response for kp in keypoints]) if keypoints else 0,
                'response_std': np.std([kp.response for kp in keypoints]) if keypoints else 0,
                'octave_mean': np.mean([kp.octave for kp in keypoints]) if keypoints else 0,
                'size_mean': np.mean([kp.size for kp in keypoints]) if keypoints else 0,
                'size_std': np.std([kp.size for kp in keypoints]) if keypoints else 0
            }
        else:
            # Default values when no keypoints detected
            sift_features = {
                'keypoint_count': 0,
                'descriptor_mean': 0,
                'descriptor_std': 0,
                'descriptor_max': 0,
                'descriptor_min': 0,
                'response_mean': 0,
                'response_std': 0,
                'octave_mean': 0,
                'size_mean': 0,
                'size_std': 0
            }
        
        return sift_features
    
    def process_single_image(self, img_info):
        """Process a single image and extract all features"""
        try:
            # Load image
            image = cv2.imread(img_info['path'])
            if image is None:
                print(f"⚠️ Could not load image: {img_info['path']}")
                return None
            
            # Resize image for consistent processing
            image = cv2.resize(image, (256, 256))
            
            # Extract HSV features
            hsv_features = self.extract_hsv_features(image)
            
            # Extract edge features
            edge_features = self.extract_edge_features(image)
            
            # Extract SIFT features
            sift_features = self.extract_sift_features(image)
            
            # Combine all features
            features = {
                'filename': img_info['filename'],
                'dataset': img_info['dataset'],
                'relative_path': img_info['relative_path'],
                
                # HSV features
                'hue_mean': hsv_features[0],
                'hue_std': hsv_features[1],
                'saturation_mean': hsv_features[2],
                'saturation_std': hsv_features[3],
                'value_mean': hsv_features[4],
                'value_std': hsv_features[5],
                
                # Edge features
                'edge_density_low': edge_features[0],
                'edge_density_high': edge_features[1],
                'total_edges_low': edge_features[2],
                'total_edges_high': edge_features[3],
                
                # SIFT features
                **sift_features,
                
                # Image metadata
                'image_width': image.shape[1],
                'image_height': image.shape[0],
                'processing_timestamp': time.time()
            }
            
            return features
            
        except Exception as e:
            print(f"❌ Error processing {img_info['filename']}: {e}")
            return None
    
    def extract_features_from_all_datasets(self, max_images_per_dataset=200):
        """Extract features from all collected images"""
        print(f"\n🔬 Starting feature extraction (max {max_images_per_dataset} images per dataset)...")
        
        all_features = []
        
        for dataset_name, images in self.datasets.items():
            print(f"\n📊 Processing {dataset_name}...")
            
            # Limit images for processing efficiency
            images_to_process = images[:max_images_per_dataset] if max_images_per_dataset else images
            
            progress_bar = tqdm(images_to_process, desc=f"Processing {dataset_name}")
            
            for img_info in progress_bar:
                features = self.process_single_image(img_info)
                if features:
                    all_features.append(features)
                
                # Update progress bar description
                progress_bar.set_description(f"Processing {dataset_name} - {len(all_features)} features extracted")
        
        self.all_features = all_features
        print(f"\n✅ Feature extraction completed! Total features: {len(all_features)}")
        return all_features
    
    def apply_pca_analysis(self, n_components=10):
        """Apply PCA dimensionality reduction"""
        print(f"\n🧮 Applying PCA analysis (n_components={n_components})...")
        
        if not self.all_features:
            print("❌ No features available for PCA analysis")
            return None
        
        # Prepare feature matrix for PCA
        feature_matrix = []
        for features in self.all_features:
            # Combine HSV, edge, and SIFT features for PCA
            feature_vector = [
                features['hue_mean'], features['hue_std'],
                features['saturation_mean'], features['saturation_std'],
                features['value_mean'], features['value_std'],
                features['edge_density_low'], features['edge_density_high'],
                features['total_edges_low'], features['total_edges_high'],
                features['keypoint_count'], features['descriptor_mean'],
                features['descriptor_std'], features['response_mean'],
                features['size_mean']
            ]
            feature_matrix.append(feature_vector)
        
        feature_matrix = np.array(feature_matrix)
        
        # Standardize features
        scaler = StandardScaler()
        feature_matrix_scaled = scaler.fit_transform(feature_matrix)
        
        # Apply PCA
        pca = PCA(n_components=n_components)
        pca_features = pca.fit_transform(feature_matrix_scaled)
        
        # Add PCA features back to original features
        for i, features in enumerate(self.all_features):
            for j in range(n_components):
                features[f'pca_component_{j+1}'] = pca_features[i, j]
            
            # Add explained variance ratio
            features['pca_explained_variance_ratio'] = sum(pca.explained_variance_ratio_)
        
        print(f"✅ PCA analysis completed!")
        print(f"📊 Explained variance ratio: {pca.explained_variance_ratio_}")
        print(f"📊 Total variance explained: {sum(pca.explained_variance_ratio_):.3f}")
        
        return pca, scaler
    
    def save_results(self, output_dir="unified_extracted_features"):
        """Save all extracted features and analysis"""
        print(f"\n💾 Saving results to {output_dir}...")
        
        # Create output directory
        output_path = os.path.join(self.base_path, output_dir)
        os.makedirs(output_path, exist_ok=True)
        
        # Save features as CSV
        df = pd.DataFrame(self.all_features)
        csv_path = os.path.join(output_path, 'unified_features.csv')
        df.to_csv(csv_path, index=False)
        print(f"📊 CSV saved: {csv_path}")
        
        # Save features as JSON (convert numpy types to Python types)
        json_path = os.path.join(output_path, 'unified_features.json')
        
        # Convert numpy types to JSON-serializable types
        json_features = []
        for feature in self.all_features:
            json_feature = {}
            for k, v in feature.items():
                if isinstance(v, (np.integer, np.floating)):
                    json_feature[k] = float(v)
                elif isinstance(v, np.ndarray):
                    json_feature[k] = v.tolist()
                else:
                    json_feature[k] = v
            json_features.append(json_feature)
        
        with open(json_path, 'w') as f:
            json.dump(json_features, f, indent=2)
        print(f"📄 JSON saved: {json_path}")
        
        # Generate summary report
        self.generate_analysis_report(output_path)
        
        # Create visualizations
        self.create_visualizations(output_path)
        
        print(f"✅ All results saved to {output_path}")
    
    def generate_analysis_report(self, output_path):
        """Generate comprehensive analysis report"""
        report_path = os.path.join(output_path, 'UNIFIED_ANALYSIS_REPORT.txt')
        
        # Calculate statistics
        dataset_counts = {}
        for features in self.all_features:
            dataset = features['dataset']
            dataset_counts[dataset] = dataset_counts.get(dataset, 0) + 1
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("🔬 UNIFIED DATASET FEATURE EXTRACTION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("📊 DATASET SUMMARY\n")
            f.write("-" * 20 + "\n")
            for dataset, count in dataset_counts.items():
                f.write(f"• {dataset}: {count} images processed\n")
            f.write(f"• Total images: {sum(dataset_counts.values())}\n\n")
            
            f.write("🎯 EXTRACTED FEATURES\n")
            f.write("-" * 20 + "\n")
            f.write("• HSV Color Features (6): hue_mean, hue_std, saturation_mean, saturation_std, value_mean, value_std\n")
            f.write("• Edge Detection Features (4): edge_density_low, edge_density_high, total_edges_low, total_edges_high\n")
            f.write("• SIFT Features (10): keypoint_count, descriptor_mean/std/max/min, response_mean/std, octave_mean, size_mean/std\n")
            f.write("• PCA Features (10): Principal components for dimensionality reduction\n")
            f.write("• Total: 30 quantitative features per image\n\n")
            
            f.write("🔍 PCA vs SIFT ANALYSIS\n")
            f.write("-" * 25 + "\n")
            f.write("• PCA: Effective for dimensionality reduction and noise removal\n")
            f.write("• SIFT: Robust for scale and rotation invariant feature detection\n")
            f.write("• Combined approach provides comprehensive feature representation\n")
            f.write("• Suitable for YOLOv8 training pipeline integration\n\n")
            
            f.write("🚀 NEXT STEPS\n")
            f.write("-" * 12 + "\n")
            f.write("1. Use extracted features for YOLOv8 model training enhancement\n")
            f.write("2. Compare PCA vs SIFT effectiveness for retail object detection\n")
            f.write("3. Integrate with web application backend for real-time inference\n")
            f.write("4. Optimize feature selection for 20 FPS performance target\n\n")
            
            f.write("📈 PERFORMANCE METRICS\n")
            f.write("-" * 20 + "\n")
            if self.all_features:
                sample_features = self.all_features[0]
                f.write(f"• Processing timestamp: {sample_features.get('processing_timestamp', 'N/A')}\n")
                f.write(f"• Image resolution: {sample_features.get('image_width', 'N/A')}x{sample_features.get('image_height', 'N/A')}\n")
                f.write(f"• Average SIFT keypoints: {np.mean([f.get('keypoint_count', 0) for f in self.all_features]):.1f}\n")
            
        print(f"📋 Analysis report saved: {report_path}")
    
    def create_visualizations(self, output_path):
        """Create feature visualization plots"""
        print("📈 Creating visualizations...")
        
        if not self.all_features:
            print("❌ No features available for visualization")
            return
        
        df = pd.DataFrame(self.all_features)
        
        # Dataset distribution pie chart
        plt.figure(figsize=(10, 6))
        dataset_counts = df['dataset'].value_counts()
        plt.pie(dataset_counts.values, labels=dataset_counts.index, autopct='%1.1f%%')
        plt.title('Dataset Distribution')
        plt.savefig(os.path.join(output_path, 'dataset_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # HSV features comparison
        plt.figure(figsize=(15, 5))
        hsv_features = ['hue_mean', 'saturation_mean', 'value_mean']
        for i, feature in enumerate(hsv_features):
            plt.subplot(1, 3, i+1)
            for dataset in df['dataset'].unique():
                data = df[df['dataset'] == dataset][feature]
                plt.hist(data, alpha=0.7, label=dataset, bins=20)
            plt.title(f'{feature} Distribution')
            plt.xlabel(feature)
            plt.ylabel('Frequency')
            plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'hsv_features_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # SIFT vs PCA comparison
        plt.figure(figsize=(12, 6))
        
        # SIFT keypoint distribution
        plt.subplot(1, 2, 1)
        for dataset in df['dataset'].unique():
            data = df[df['dataset'] == dataset]['keypoint_count']
            plt.hist(data, alpha=0.7, label=dataset, bins=20)
        plt.title('SIFT Keypoint Count Distribution')
        plt.xlabel('Keypoint Count')
        plt.ylabel('Frequency')
        plt.legend()
        
        # PCA component 1 distribution
        plt.subplot(1, 2, 2)
        if 'pca_component_1' in df.columns:
            for dataset in df['dataset'].unique():
                data = df[df['dataset'] == dataset]['pca_component_1']
                plt.hist(data, alpha=0.7, label=dataset, bins=20)
            plt.title('PCA Component 1 Distribution')
            plt.xlabel('PCA Component 1')
            plt.ylabel('Frequency')
            plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'sift_vs_pca_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Visualizations created successfully!")


"""Main execution function"""
print("🚀 UNIFIED DATASET FEATURE EXTRACTION PIPELINE")
print("=" * 50)
response = input("🚀 Start unified feature extraction? (y/n): ").lower().strip()

if response == 'y' or response == 'yes':
    # Initialize processor
    processor = UnifiedDatasetProcessor()

    # Load dataset information
    class_mapping = processor.load_dataset_info()

    # Collect images from all datasets
    total_images = processor.collect_images_from_datasets()
    
    # Extract features (limit to 200 images per dataset for efficiency)
    features = processor.extract_features_from_all_datasets(max_images_per_dataset=None)
    
    # Apply PCA analysis
    pca, scaler = processor.apply_pca_analysis(n_components=10)
    
    # Save all results
    processor.save_results()
    
    print("\n🎉 FEATURE EXTRACTION PIPELINE COMPLETED!")
    print("📁 Check 'unified_extracted_features' folder for results")
    print("🔗 Ready for YOLOv8 training integration!")

else:
    print("⏹️ Feature extraction cancelled.")
