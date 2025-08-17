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
    
    return veg_mask

def detect_crops_and_trees(image, min_area=1000, max_area=1000000):
    """Enhanced detection of crops and trees with improved accuracy"""
    # Enhance image quality
    enhanced = enhance_image(image)
    
    # Multi-channel analysis for better segmentation
    # 1. Vegetation index (ExG)
    veg_mask = compute_vegetation_mask(enhanced)
    
    # 2. Color-based segmentation (HSV)
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    
    # Green range for vegetation
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # 3. Texture analysis
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Canny edge detection
    edges = cv2.Canny(blurred, 50, 150)
    
    # Combine vegetation and color masks
    combined_mask = cv2.bitwise_or(veg_mask, green_mask)
    
    # Clean up the mask with morphological operations
    kernel = np.ones((5, 5), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours in the combined mask
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours by area and shape
    valid_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            # Calculate shape metrics
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                # Approximation of the contour
                epsilon = 0.02 * perimeter
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                
                # Convexity check
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = float(area) / hull_area if hull_area > 0 else 0
                
                # Accept contours with reasonable solidity (not too irregular)
                if solidity > 0.7:
                    valid_contours.append(cnt)
    
    # Create result image with color-coded areas
    result = image.copy()
    
    # Draw contours with different colors based on size
    for i, cnt in enumerate(valid_contours):
        area = cv2.contourArea(cnt)
        
        # Color scheme: larger areas in green, medium in blue, smaller in red
        if area > 50000:
            color = (0, 255, 0)  # Green for large areas (likely fields)
            label = "Field"
        elif area > 10000:
            color = (255, 0, 0)  # Blue for medium areas (likely tree clusters)
            label = "Tree Cluster"
        else:
            color = (0, 0, 255)  # Red for smaller areas (likely individual trees)
            label = "Tree"
        
        # Draw contour
        cv2.drawContours(result, [cnt], -1, color, 2)
        
        # Add label
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(result, label, (cx-20, cy), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Calculate bounding boxes for valid contours
    boxes = [cv2.boundingRect(cnt) for cnt in valid_contours]
    
    return result, boxes, valid_contours, combined_mask

# Load the stitched image
stitched_image = cv2.imread('stitchedOutput1.png')

# Detect crops and trees
result, crop_tree_boxes = detect_crops_and_trees(stitched_image)

# Display the result
cv2.imshow('Crop and Tree Detection', result)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Print the bounding boxes of detected crops and trees
print("Detected Crop and Tree Boxes:")
for box in crop_tree_boxes:
    print(box)

# Save the image showing the detected areas outlined
cv2.imwrite('detected_areas.jpg', result)

def detect_disease(image, min_area=50, max_area=5000):
    """Enhanced disease detection with multi-channel analysis for improved accuracy"""
    # Enhance image quality
    enhanced = enhance_image(image)
    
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
        if min_area <= area <= max_area:
            # Calculate shape metrics
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                # Circularity (many disease spots are somewhat circular)
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                
                # Many disease spots have circularity between 0.2 and 0.9
                if 0.2 <= circularity <= 0.9:
                    valid_contours.append(cnt)
    
    # Create result image with color-coded disease areas
    result_image = image.copy()
    
    # Draw contours with different colors based on size and calculate severity
    total_disease_area = 0
    total_image_area = image.shape[0] * image.shape[1]
    
    for i, cnt in enumerate(valid_contours):
        area = cv2.contourArea(cnt)
        total_disease_area += area
        
        # Draw contour with red color for disease
        cv2.drawContours(result_image, [cnt], -1, (0, 0, 255), 2)
        
        # Add disease spot number
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(result_image, f"D{i+1}", (cx-10, cy), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    # Calculate disease severity (percentage of affected area)
    disease_severity = (total_disease_area / total_image_area) * 100
    
    # Add severity information to the image
    severity_text = f"Disease Severity: {disease_severity:.2f}%"
    cv2.putText(result_image, severity_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    
    # Print information
    print(f"Number of disease spots detected: {len(valid_contours)}")
    print(f"Disease severity: {disease_severity:.2f}%")
    
    return valid_contours, result_image, disease_severity




# Process each cropped image (assuming crop_tree_boxes contains the bounding boxes)
for box in crop_tree_boxes:
    x, y, w, h = box
    cropped_image = stitched_image[y:y+h, x:x+w]  # Crop the image to the bounding box
    diseases, result_image, severity = detect_disease(cropped_image)
    
    # Save the disease detection result for each area
    result_filename = f'disease_detection_{x}_{y}.jpg'
    cv2.imwrite(result_filename, result_image)
    
    # Print disease information for each cropped area
    print(f"Area at ({x},{y}): {len(diseases)} disease spots detected, {severity:.2f}% severity")
    
    # Add severity classification
    severity_level = "Low"
    if severity > 5.0:
        severity_level = "Moderate"
    if severity > 15.0:
        severity_level = "High"
    
    print(f"Disease severity level: {severity_level}")
    
    # Wait for key press (can be removed in production)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
cv2.imwrite('detected_diseases.jpg', result_image)