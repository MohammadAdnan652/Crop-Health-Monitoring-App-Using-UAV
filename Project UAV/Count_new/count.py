import cv2
import numpy as np
import os

def enhance_image(img):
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

def compute_vegetation_mask(img, sensitivity=1.2):
    """Compute improved vegetation mask using ExG (Excess Green) index"""
    # Convert to float for calculations
    bgr = img.astype(np.float32)
    b = bgr[:, :, 0]
    g = bgr[:, :, 1]
    r = bgr[:, :, 2]
    
    # Calculate ExG (Excess Green Index)
    exg = 2 * g - r - b
    
    # Normalize to 0-255
    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Apply Gaussian blur to reduce noise
    exg_blur = cv2.GaussianBlur(exg_norm, (5, 5), 0)
    
    # Use Otsu's method for automatic thresholding
    otsu_val, _ = cv2.threshold(exg_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Adjust threshold by sensitivity
    adjusted_thresh = int(np.clip(otsu_val / max(1e-6, sensitivity), 0, 255))
    
    # Apply threshold to get binary mask
    _, veg_mask = cv2.threshold(exg_blur, adjusted_thresh, 255, cv2.THRESH_BINARY)
    
    # Additional HSV-based filtering for better vegetation detection
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define range for green color in HSV
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    
    # Create mask for green areas
    hsv_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Combine ExG and HSV masks
    combined_mask = cv2.bitwise_and(veg_mask, hsv_mask)
    
    # Apply morphological operations to clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    
    return combined_mask

def count_trees(image_path, min_area=1000, max_area=50000, sensitivity=1.2, show_result=True):
    """Count trees with improved accuracy using advanced image processing techniques"""
    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return 0, None
    
    # Create a copy for visualization
    result_img = img.copy()
    
    # Enhance image quality
    enhanced_img = enhance_image(img)
    
    # Generate vegetation mask
    veg_mask = compute_vegetation_mask(enhanced_img, sensitivity)
    
    # Apply watershed algorithm to separate touching trees
    # Distance transform
    dist = cv2.distanceTransform(veg_mask, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    
    # Find peaks (sure foreground)
    _, sure_fg = cv2.threshold((dist_norm * 255).astype(np.uint8), 0.7 * 255, 255, cv2.THRESH_BINARY)
    
    # Find unknown region (not sure background or foreground)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(veg_mask, sure_fg)
    
    # Marker labeling
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1  # Add 1 to all labels so that background is 1 instead of 0
    markers[unknown == 255] = 0  # Mark unknown region with 0
    
    # Apply watershed
    markers = cv2.watershed(enhanced_img, markers)
    
    # Create mask of segmented regions
    segmented = np.zeros_like(veg_mask)
    segmented[markers > 1] = 255
    
    # Find contours of segmented regions
    contours, _ = cv2.findContours(segmented, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area and shape
    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            # Calculate circularity
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                # Trees typically have circularity between 0.3 and 0.9
                if 0.3 <= circularity <= 0.9:
                    valid_contours.append(cnt)
    
    # Draw contours and count on the result image
    cv2.drawContours(result_img, valid_contours, -1, (0, 255, 0), 2)
    
    # Add count text and circles at centroids
    for i, cnt in enumerate(valid_contours):
        # Calculate centroid
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            # Fallback to bounding box center if moments method fails
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w // 2, y + h // 2
        
        # Draw circle at centroid
        cv2.circle(result_img, (cx, cy), 10, (0, 0, 255), -1)
        
        # Add tree number
        cv2.putText(result_img, str(i+1), (cx-10, cy+5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # Save the result image
    if show_result:
        output_dir = os.path.dirname(image_path)
        output_path = os.path.join(output_dir, 'counted_trees.png')
        cv2.imwrite(output_path, result_img)
        print(f"Result saved to {output_path}")
    
    tree_count = len(valid_contours)
    print(f"Number of trees detected: {tree_count}")
    
    return tree_count, result_img

# Main execution
if __name__ == "__main__":
    # Use the stitched image or any other input image
    image_path = 'stitchedOutput1.png'
    if not os.path.exists(image_path):
        print(f"Warning: {image_path} not found. Using default filtered image.")
        image_path = 'filtered_green_image.png'
    
    count, _ = count_trees(image_path, min_area=1000, max_area=50000, sensitivity=1.2)
