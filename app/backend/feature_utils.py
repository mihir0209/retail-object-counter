"""
Feature Enhancement Utilities for YOLOv8 Detections
====================================================
Integrates FA1 feature extraction (SIFT, HSV, PCA, Edge) with FA2 deep learning.

This module provides real-time feature extraction and quality assessment
for detected objects to enhance YOLOv8 predictions.

Features:
- HSV color feature extraction
- SIFT keypoint detection and analysis
- Edge density calculation
- Quality scoring based on feature statistics

Author: FA2 Computer Vision Project
Date: October 2025
"""

import cv2
import numpy as np
import pandas as pd
import json
import os
from typing import Dict, Optional, Tuple

class FeatureExtractor:
    """Extract and analyze features from image regions"""
    
    def __init__(self, features_csv_path: Optional[str] = None):
        """
        Initialize feature extractor with optional pre-computed statistics
        
        Args:
            features_csv_path: Path to CSV with pre-extracted feature statistics
        """
        self.feature_stats = None
        
        # Try to load pre-computed feature statistics
        if features_csv_path and os.path.exists(features_csv_path):
            self.load_feature_statistics(features_csv_path)
        else:
            # Use default statistics if no file provided
            self.set_default_statistics()
    
    def load_feature_statistics(self, csv_path: str):
        """Load feature statistics from pre-extracted features CSV"""
        try:
            df = pd.read_csv(csv_path)
            
            self.feature_stats = {
                'sift_keypoints': {
                    'mean': df['keypoint_count'].mean(),
                    'std': df['keypoint_count'].std(),
                    'min': df['keypoint_count'].min(),
                    'max': df['keypoint_count'].max()
                },
                'edge_density': {
                    'mean': df['edge_density_high'].mean(),
                    'std': df['edge_density_high'].std()
                },
                'saturation': {
                    'mean': df['saturation_mean'].mean(),
                    'std': df['saturation_mean'].std()
                },
                'hue': {
                    'mean': df['hue_mean'].mean(),
                    'std': df['hue_std'].mean()
                }
            }
            
            print(f"✅ Loaded feature statistics from: {csv_path}")
            print(f"   Average SIFT keypoints: {self.feature_stats['sift_keypoints']['mean']:.1f}")
            print(f"   Average edge density: {self.feature_stats['edge_density']['mean']:.3f}")
            
        except Exception as e:
            print(f"⚠️ Could not load feature statistics: {e}")
            self.set_default_statistics()
    
    def set_default_statistics(self):
        """Set default feature statistics based on typical retail images"""
        self.feature_stats = {
            'sift_keypoints': {
                'mean': 534.9,  # From extracted features report
                'std': 200.0,
                'min': 0,
                'max': 2000
            },
            'edge_density': {
                'mean': 0.15,
                'std': 0.05
            },
            'saturation': {
                'mean': 100.0,
                'std': 30.0
            },
            'hue': {
                'mean': 90.0,
                'std': 50.0
            }
        }
        print("📊 Using default feature statistics")
    
    def extract_region_features(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Dict]:
        """
        Extract comprehensive features from a bounding box region
        
        Args:
            image: Input image (BGR format)
            bbox: Bounding box as (x1, y1, x2, y2) in absolute coordinates
        
        Returns:
            Dictionary containing extracted features or None if extraction fails
        """
        try:
            x1, y1, x2, y2 = map(int, bbox)
            
            # Validate bbox
            if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0:
                return None
            
            # Crop region with bounds checking
            h, w = image.shape[:2]
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            
            region = image[y1:y2, x1:x2]
            
            if region.size == 0 or region.shape[0] < 10 or region.shape[1] < 10:
                return None
            
            # Resize for consistent feature extraction (smaller for speed)
            region_resized = cv2.resize(region, (128, 128))
            
            # Extract HSV features
            hsv_features = self._extract_hsv_features(region_resized)
            
            # Extract edge features
            edge_features = self._extract_edge_features(region_resized)
            
            # Extract SIFT features (lightweight version)
            sift_features = self._extract_sift_features(region_resized)
            
            # Combine all features
            return {
                **hsv_features,
                **edge_features,
                **sift_features,
                'bbox_area': (x2 - x1) * (y2 - y1),
                'bbox_aspect_ratio': (x2 - x1) / max(1, (y2 - y1))
            }
            
        except Exception as e:
            print(f"⚠️ Feature extraction error: {e}")
            return None
    
    def _extract_hsv_features(self, region: np.ndarray) -> Dict:
        """Extract HSV color space features"""
        try:
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            
            return {
                'hue_mean': float(np.mean(hsv[:, :, 0])),
                'saturation_mean': float(np.mean(hsv[:, :, 1])),
                'value_mean': float(np.mean(hsv[:, :, 2])),
                'saturation_std': float(np.std(hsv[:, :, 1]))
            }
        except:
            return {
                'hue_mean': 0.0,
                'saturation_mean': 0.0,
                'value_mean': 0.0,
                'saturation_std': 0.0
            }
    
    def _extract_edge_features(self, region: np.ndarray) -> Dict:
        """Extract edge detection features"""
        try:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            
            # High threshold Canny edges
            edges = cv2.Canny(gray, 100, 200)
            edge_pixels = np.sum(edges > 0)
            total_pixels = edges.shape[0] * edges.shape[1]
            
            return {
                'edge_density': float(edge_pixels / total_pixels),
                'edge_count': int(edge_pixels)
            }
        except:
            return {
                'edge_density': 0.0,
                'edge_count': 0
            }
    
    def _extract_sift_features(self, region: np.ndarray) -> Dict:
        """Extract SIFT keypoint features (lightweight version)"""
        try:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            
            # Create SIFT detector with limited keypoints for speed
            sift = cv2.SIFT_create(nfeatures=50)
            
            # Detect keypoints
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            
            if keypoints and len(keypoints) > 0:
                return {
                    'keypoint_count': len(keypoints),
                    'keypoint_response_mean': float(np.mean([kp.response for kp in keypoints])),
                    'keypoint_size_mean': float(np.mean([kp.size for kp in keypoints]))
                }
            else:
                return {
                    'keypoint_count': 0,
                    'keypoint_response_mean': 0.0,
                    'keypoint_size_mean': 0.0
                }
        except:
            return {
                'keypoint_count': 0,
                'keypoint_response_mean': 0.0,
                'keypoint_size_mean': 0.0
            }
    
    def calculate_quality_score(self, region_features: Optional[Dict]) -> float:
        """
        Calculate quality score for a detection using extracted features
        
        Quality score components:
        1. SIFT keypoints (40% weight) - more keypoints indicate textured objects
        2. Edge density (30% weight) - moderate edges indicate clear boundaries
        3. Color saturation (30% weight) - colorful objects are typically valid detections
        
        Args:
            region_features: Features extracted from detection region
        
        Returns:
            Quality score between 0.0 and 1.0
        """
        if region_features is None or self.feature_stats is None:
            return 0.5  # Default neutral score
        
        score = 0.0
        weights = 0.0
        
        # SIFT keypoint score (40% weight)
        if 'keypoint_count' in region_features:
            kp_count = region_features['keypoint_count']
            kp_mean = self.feature_stats['sift_keypoints']['mean']
            
            # Normalize: 0-2x mean maps to 0-1
            kp_normalized = min(kp_count / (kp_mean + 1e-6), 2.0) / 2.0
            score += kp_normalized * 0.4
            weights += 0.4
        
        # Edge density score (30% weight)
        if 'edge_density' in region_features:
            edge_density = region_features['edge_density']
            edge_mean = self.feature_stats['edge_density']['mean']
            edge_std = self.feature_stats['edge_density']['std']
            
            # Moderate edges are good (not too many, not too few)
            edge_diff = abs(edge_density - edge_mean)
            edge_score = max(0, 1.0 - (edge_diff / (edge_std + 1e-6)))
            edge_score = min(edge_score, 1.0)
            
            score += edge_score * 0.3
            weights += 0.3
        
        # Saturation score (30% weight)
        if 'saturation_mean' in region_features:
            saturation = region_features['saturation_mean']
            # Normalize saturation (0-255 range)
            sat_score = min(saturation / 255.0, 1.0)
            
            score += sat_score * 0.3
            weights += 0.3
        
        # Calculate final normalized score
        final_score = score / (weights + 1e-6) if weights > 0 else 0.5
        
        return float(min(max(final_score, 0.0), 1.0))  # Clamp to [0, 1]
    
    def enhance_detection(self, image: np.ndarray, bbox: Tuple[int, int, int, int], 
                         yolo_confidence: float) -> Dict:
        """
        Enhance a YOLO detection with feature-based quality assessment
        
        Args:
            image: Input image
            bbox: Bounding box (x1, y1, x2, y2)
            yolo_confidence: Original YOLO confidence score
        
        Returns:
            Dictionary with enhanced detection information
        """
        # Extract features from region
        features = self.extract_region_features(image, bbox)
        
        # Calculate quality score
        quality_score = self.calculate_quality_score(features)
        
        # Combined score (YOLO confidence + feature quality)
        combined_score = (yolo_confidence * 0.7) + (quality_score * 0.3)
        
        return {
            'yolo_confidence': float(yolo_confidence),
            'feature_quality': float(quality_score),
            'combined_score': float(combined_score),
            'features': features if features else {}
        }
