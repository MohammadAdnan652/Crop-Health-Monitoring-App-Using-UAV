import cv2
import numpy as np
import os
import glob
from pathlib import Path
import json
from datetime import datetime
import config

class BatchProcessor:
    def __init__(self, input_dir="images_nadir_RGB", output_dir="processed"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}
        self.last_disease_severity = 0.0  # Initialize disease severity tracking
        
    def process_all_images(self):
        """Process all images in the input directory"""
        image_files = list(self.input_dir.glob("*.jpg")) + list(self.input_dir.glob("*.png"))
        
        if not image_files:
            print(f"No images found in {self.input_dir}")
            return
            
        print(f"Found {len(image_files)} images to process")
        
        for i, image_file in enumerate(image_files):
            print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")
            self.process_single_image(image_file)
            
        self.save_results()
        
    def process_single_image(self, image_path):
        """Process a single image with all available methods"""
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Could not load image: {image_path}")
            return
            
        results = {
            'filename': image_path.name,
            'timestamp': datetime.now().isoformat(),
            'image_size': img.shape,
            'tree_count': 0,
            'object_count': 0,
            'area_count': 0,
            'disease_count': 0
        }
        
        # Tree counting
        try:
            tree_count = self.count_trees(img)
            results['tree_count'] = tree_count
        except Exception as e:
            print(f"Error in tree counting: {e}")
            
        # Object counting
        try:
            object_count = self.count_objects(img)
            results['object_count'] = object_count
        except Exception as e:
            print(f"Error in object counting: {e}")
            
        # Area detection
        try:
            area_count = self.detect_areas(img)
            results['area_count'] = area_count
        except Exception as e:
            print(f"Error in area detection: {e}")
            
        # Disease detection
        try:
            disease_count = self.detect_diseases(img)
            results['disease_count'] = disease_count
            # Store disease severity if diseases were detected
            if disease_count > 0:
                results['disease_severity'] = self.last_disease_severity
        except Exception as e:
            print(f"Error in disease detection: {e}")
            
        self.results[image_path.name] = results
        
    def count_trees(self, img):
        """Count trees in the image"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 4)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > config.DEFAULT_MIN_TREE_AREA]
        return len(valid_contours)
        
    def count_objects(self, img):
        """Count green objects in the image"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_green = np.array(config.GREEN_LOWER)
        upper_green = np.array(config.GREEN_UPPER)
        mask = cv2.inRange(hsv, lower_green, upper_green)
        filtered_image = cv2.bitwise_and(img, img, mask=mask)
        gray_image = cv2.cvtColor(filtered_image, cv2.COLOR_BGR2GRAY)
        _, binary_image = cv2.threshold(gray_image, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > config.DEFAULT_MIN_OBJECT_AREA]
        return len(large_contours)
        
    def detect_areas(self, img):
        """Detect areas in the image"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, config.STITCHING_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return len(contours)
        
    def enhance_image(self, img):
        """Enhance image quality for better detection accuracy"""
        if img is None or img.size == 0:
            return img
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        lab[:,:,0] = clahe.apply(lab[:,:,0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Apply bilateral filter for noise reduction while preserving edges
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        return enhanced
        
    def detect_diseases(self, img):
        """Enhanced disease detection with multi-channel analysis for improved accuracy"""
        # Enhance image quality
        enhanced = self.enhance_image(img)
        
        # Multi-channel analysis for better disease detection
        
        # 1. HSV color space analysis (captures yellowing, browning, and other discoloration)
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        
        # Define multiple color ranges for different disease symptoms
        # Yellow/brown (common in many plant diseases)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([30, 255, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        # Brown/rust colors
        lower_brown = np.array([0, 100, 20])
        upper_brown = np.array([20, 255, 200])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        
        # White/gray (powdery mildew)
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        
        # Also use the config values for compatibility
        config_mask = cv2.inRange(hsv, np.array(config.DISEASE_LOWER), np.array(config.DISEASE_UPPER))
        
        # 2. LAB color space analysis (better for subtle color differences)
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Threshold a-channel (green-red) to detect chlorosis
        _, a_thresh = cv2.threshold(a_channel, 128, 255, cv2.THRESH_BINARY)
        
        # 3. Texture analysis for spots and lesions
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Local contrast enhancement to highlight spots
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(blurred)
        
        # Edge detection to find lesion boundaries
        edges = cv2.Canny(enhanced_gray, 50, 150)
        
        # Combine all masks for comprehensive detection
        combined_mask = cv2.bitwise_or(yellow_mask, brown_mask)
        combined_mask = cv2.bitwise_or(combined_mask, white_mask)
        combined_mask = cv2.bitwise_or(combined_mask, config_mask)
        combined_mask = cv2.bitwise_or(combined_mask, a_thresh)
        
        # Clean up the mask with morphological operations
        kernel = np.ones((3, 3), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours in the combined mask
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and shape
        valid_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if config.DEFAULT_MIN_DISEASE_AREA <= area <= config.DEFAULT_MAX_DISEASE_AREA:
                # Calculate shape metrics
                perimeter = cv2.arcLength(cnt, True)
                if perimeter > 0:
                    # Circularity (many disease spots are somewhat circular)
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    
                    # Many disease spots have circularity between 0.2 and 0.9
                    if 0.2 <= circularity <= 0.9:
                        valid_contours.append(cnt)
        
        # Calculate disease severity (percentage of affected area)
        total_disease_area = sum(cv2.contourArea(cnt) for cnt in valid_contours)
        total_image_area = img.shape[0] * img.shape[1]
        disease_severity = (total_disease_area / total_image_area) * 100
        
        # Store the severity for reporting
        self.last_disease_severity = disease_severity
        
        return len(valid_contours)
        
    def save_results(self):
        """Save processing results to JSON file"""
        results_file = self.output_dir / "batch_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to {results_file}")
        
    def generate_summary(self):
        """Generate a summary of all results"""
        if not self.results:
            print("No results to summarize")
            return
            
        total_images = len(self.results)
        total_trees = sum(r['tree_count'] for r in self.results.values())
        total_objects = sum(r['object_count'] for r in self.results.values())
        total_areas = sum(r['area_count'] for r in self.results.values())
        total_diseases = sum(r['disease_count'] for r in self.results.values())
        
        # Add disease severity to each result if not already present
        for img_name, result in self.results.items():
            if 'disease_severity' not in result and result['disease_count'] > 0:
                result['disease_severity'] = self.last_disease_severity
        
        # Calculate average disease severity across all images with diseases
        disease_images = [r for r in self.results.values() if r.get('disease_count', 0) > 0]
        avg_disease_severity = sum(r.get('disease_severity', 0) for r in disease_images) / len(disease_images) if disease_images else 0
        
        summary = {
            'summary': {
                'total_images_processed': total_images,
                'total_trees_detected': total_trees,
                'total_objects_detected': total_objects,
                'total_areas_detected': total_areas,
                'total_diseases_detected': total_diseases,
                'average_trees_per_image': total_trees / total_images if total_images > 0 else 0,
                'average_objects_per_image': total_objects / total_images if total_images > 0 else 0,
                'average_areas_per_image': total_areas / total_images if total_images > 0 else 0,
                'average_diseases_per_image': total_diseases / total_images if total_images > 0 else 0,
                'average_disease_severity': avg_disease_severity,
                'processing_timestamp': datetime.now().isoformat()
            },
            'detailed_results': self.results
        }
        
        summary_file = self.output_dir / "processing_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Summary saved to {summary_file}")
        
        # Print summary to console
        print("\n" + "="*50)
        print("PROCESSING SUMMARY")
        print("="*50)
        print(f"Total images processed: {total_images}")
        print(f"Total trees detected: {total_trees}")
        print(f"Total objects detected: {total_objects}")
        print(f"Total areas detected: {total_areas}")
        print(f"Total diseases detected: {total_diseases}")
        print(f"Average trees per image: {total_trees / total_images:.2f}")
        print(f"Average objects per image: {total_objects / total_images:.2f}")
        print(f"Average areas per image: {total_areas / total_images:.2f}")
        print(f"Average diseases per image: {total_diseases / total_images:.2f}")
        print("="*50)

def main():
    """Main function to run batch processing"""
    processor = BatchProcessor()
    processor.process_all_images()
    processor.generate_summary()

if __name__ == "__main__":
    main()
