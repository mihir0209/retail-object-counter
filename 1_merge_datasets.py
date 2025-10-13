"""
Dataset Merger for YOLOv8 Training
===================================
Merges all 3 datasets (Supermarket, retail, people) into one unified dataset
for comprehensive transfer learning on all 2,402 images.

Author: FA2 Computer Vision Project
Date: October 2025
"""

import os
import shutil
import yaml
from pathlib import Path
from tqdm import tqdm
import json

class DatasetMerger:
    def __init__(self, base_path="D:/CV_FA_1"):
        self.base_path = base_path
        self.datasets = [
            'Supermarket.v1i.yolov8',
            'retail.v1i.yolov8', 
            'people.v1i.yolov8'
        ]
        self.merged_path = os.path.join(base_path, 'unified_yolov8_dataset')
        self.class_mapping = {}
        self.total_classes = set()
        
    def load_dataset_info(self):
        """Load class information from each dataset"""
        print("📊 Loading dataset information...\n")
        
        for dataset_name in self.datasets:
            yaml_path = os.path.join(self.base_path, dataset_name, 'data.yaml')
            
            if os.path.exists(yaml_path):
                with open(yaml_path, 'r') as f:
                    data = yaml.safe_load(f)
                    classes = data.get('names', [])
                    
                    print(f"📁 {dataset_name}:")
                    print(f"   Classes: {classes}")
                    print(f"   Count: {len(classes)} classes\n")
                    
                    self.class_mapping[dataset_name] = classes
                    self.total_classes.update(classes)
        
        print(f"✅ Total unique classes across all datasets: {len(self.total_classes)}")
        print(f"   {sorted(self.total_classes)}\n")
        
    def create_merged_structure(self):
        """Create directory structure for merged dataset"""
        print("📁 Creating merged dataset structure...")
        
        # Create base directory
        os.makedirs(self.merged_path, exist_ok=True)
        
        # Create train/valid/test directories
        for split in ['train', 'valid', 'test']:
            for folder in ['images', 'labels']:
                path = os.path.join(self.merged_path, split, folder)
                os.makedirs(path, exist_ok=True)
        
        print(f"✅ Created structure at: {self.merged_path}\n")
        
    def create_unified_class_mapping(self):
        """Create unified class mapping for all datasets"""
        print("🔄 Creating unified class mapping...\n")
        
        # Create a unified list of all unique classes
        unified_classes = sorted(list(self.total_classes))
        
        # Create mapping from old class IDs to new unified IDs
        self.dataset_class_remapping = {}
        
        for dataset_name in self.datasets:
            old_classes = self.class_mapping[dataset_name]
            remapping = {}
            
            for old_id, class_name in enumerate(old_classes):
                new_id = unified_classes.index(class_name)
                remapping[old_id] = new_id
            
            self.dataset_class_remapping[dataset_name] = remapping
            
            print(f"📋 {dataset_name} class remapping:")
            for old_id, new_id in remapping.items():
                old_name = old_classes[old_id]
                print(f"   {old_name}: {old_id} → {new_id}")
            print()
        
        return unified_classes
    
    def remap_label_file(self, label_path, dataset_name):
        """Remap class IDs in a label file"""
        remapping = self.dataset_class_remapping[dataset_name]
        
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:  # Valid YOLO format: class x y w h
                    old_class_id = int(parts[0])
                    new_class_id = remapping.get(old_class_id, old_class_id)
                    new_line = f"{new_class_id} {' '.join(parts[1:])}\n"
                    new_lines.append(new_line)
            
            return new_lines
        except Exception as e:
            print(f"⚠️ Error reading label file {label_path}: {e}")
            return []
    
    def merge_datasets(self):
        """Merge all datasets into unified dataset"""
        print("🔄 Merging datasets...\n")
        
        stats = {
            'train': {'images': 0, 'labels': 0},
            'valid': {'images': 0, 'labels': 0},
            'test': {'images': 0, 'labels': 0}
        }
        
        for dataset_name in self.datasets:
            print(f"📦 Processing {dataset_name}...")
            dataset_path = os.path.join(self.base_path, dataset_name)
            
            for split in ['train', 'valid', 'test']:
                src_img_dir = os.path.join(dataset_path, split, 'images')
                src_lbl_dir = os.path.join(dataset_path, split, 'labels')
                
                if not os.path.exists(src_img_dir):
                    print(f"   ⚠️ {split} split not found, skipping...")
                    continue
                
                # Get all images
                image_files = [f for f in os.listdir(src_img_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                print(f"   📸 {split}: {len(image_files)} images")
                
                for img_file in tqdm(image_files, desc=f"   Copying {split}"):
                    # Create unique filename (prefix with dataset name)
                    prefix = dataset_name.split('.')[0]  # 'Supermarket', 'retail', 'people'
                    new_img_name = f"{prefix}_{img_file}"
                    
                    # Copy image
                    src_img = os.path.join(src_img_dir, img_file)
                    dst_img = os.path.join(self.merged_path, split, 'images', new_img_name)
                    shutil.copy2(src_img, dst_img)
                    stats[split]['images'] += 1
                    
                    # Copy and remap label
                    label_file = os.path.splitext(img_file)[0] + '.txt'
                    new_label_name = f"{prefix}_{label_file}"
                    src_lbl = os.path.join(src_lbl_dir, label_file)
                    dst_lbl = os.path.join(self.merged_path, split, 'labels', new_label_name)
                    
                    if os.path.exists(src_lbl):
                        # Remap class IDs
                        new_lines = self.remap_label_file(src_lbl, dataset_name)
                        
                        with open(dst_lbl, 'w') as f:
                            f.writelines(new_lines)
                        
                        stats[split]['labels'] += 1
                    else:
                        # Create empty label file if no labels
                        open(dst_lbl, 'w').close()
            
            print()
        
        print("✅ Merging complete!\n")
        print("📊 Merged Dataset Statistics:")
        for split, counts in stats.items():
            print(f"   {split.capitalize()}:")
            print(f"      Images: {counts['images']}")
            print(f"      Labels: {counts['labels']}")
        
        total_images = sum(counts['images'] for counts in stats.values())
        print(f"\n   Total Images: {total_images}")
        
        return stats
    
    def create_unified_yaml(self, unified_classes):
        """Create data.yaml for unified dataset"""
        print("\n📝 Creating unified data.yaml...")
        
        # Use absolute paths
        yaml_data = {
            'path': self.merged_path,
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': len(unified_classes),
            'names': unified_classes
        }
        
        yaml_path = os.path.join(self.merged_path, 'data.yaml')
        
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
        
        print(f"✅ Created: {yaml_path}")
        print(f"\n📋 YAML Contents:")
        print(f"   Path: {yaml_data['path']}")
        print(f"   Classes ({len(unified_classes)}): {unified_classes}")
        
        return yaml_path
    
    def save_merge_report(self, stats, unified_classes):
        """Save detailed merge report"""
        print("\n📊 Saving merge report...")
        
        report_path = os.path.join(self.merged_path, 'MERGE_REPORT.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("UNIFIED YOLOV8 DATASET - MERGE REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("📦 SOURCE DATASETS\n")
            f.write("-" * 20 + "\n")
            for dataset in self.datasets:
                classes = self.class_mapping[dataset]
                f.write(f"• {dataset}: {len(classes)} classes\n")
                f.write(f"  Classes: {classes}\n\n")
            
            f.write("\n🔗 UNIFIED DATASET\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total Classes: {len(unified_classes)}\n")
            f.write(f"Classes: {unified_classes}\n\n")
            
            f.write("\n📊 DATASET STATISTICS\n")
            f.write("-" * 20 + "\n")
            for split, counts in stats.items():
                f.write(f"{split.capitalize()}:\n")
                f.write(f"  Images: {counts['images']}\n")
                f.write(f"  Labels: {counts['labels']}\n\n")
            
            total = sum(c['images'] for c in stats.values())
            f.write(f"Total Images: {total}\n\n")
            
            f.write("\n🎯 CLASS REMAPPING\n")
            f.write("-" * 20 + "\n")
            for dataset_name in self.datasets:
                f.write(f"\n{dataset_name}:\n")
                remapping = self.dataset_class_remapping[dataset_name]
                old_classes = self.class_mapping[dataset_name]
                
                for old_id, new_id in remapping.items():
                    class_name = old_classes[old_id]
                    f.write(f"  {class_name}: {old_id} → {new_id}\n")
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("Ready for YOLOv8 Training!\n")
            f.write("Use: unified_yolov8_dataset/data.yaml\n")
            f.write("=" * 60 + "\n")
        
        print(f"✅ Report saved: {report_path}")
    
    def run(self):
        """Execute full dataset merge pipeline"""
        print("\n" + "=" * 60)
        print("🚀 YOLOV8 DATASET MERGER")
        print("=" * 60 + "\n")
        
        # Step 1: Load dataset info
        self.load_dataset_info()
        
        # Step 2: Create structure
        self.create_merged_structure()
        
        # Step 3: Create unified class mapping
        unified_classes = self.create_unified_class_mapping()
        
        # Step 4: Merge datasets
        stats = self.merge_datasets()
        
        # Step 5: Create YAML
        yaml_path = self.create_unified_yaml(unified_classes)
        
        # Step 6: Save report
        self.save_merge_report(stats, unified_classes)
        
        print("\n" + "=" * 60)
        print("✅ DATASET MERGE COMPLETE!")
        print("=" * 60)
        print(f"\n📁 Unified dataset location: {self.merged_path}")
        print(f"📝 Configuration file: {yaml_path}")
        print(f"\n🎯 Next Step: Run '2_train_yolo.py' to start training!")
        print("=" * 60 + "\n")
        
        return yaml_path


if __name__ == "__main__":
    print("\n🔧 Starting Dataset Merger...")
    print("This will combine all 3 datasets for comprehensive training.\n")
    
    response = input("Continue? (y/n): ").lower().strip()
    
    if response in ['y', 'yes']:
        merger = DatasetMerger()
        yaml_path = merger.run()
        
        print("\n✨ SUCCESS! You can now train YOLOv8 on all 2,402 images!")
        print(f"   Use this in training: {yaml_path}")
    else:
        print("❌ Merge cancelled.")
