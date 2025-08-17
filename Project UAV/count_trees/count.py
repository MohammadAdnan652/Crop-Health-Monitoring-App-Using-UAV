import cv2
import numpy as np

def count_trees(image_path):
    # Read the image
    img = cv2.imread('stitchedOutput1.png')
    
    # Convert the image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply adaptive thresholding to create a binary image
    binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours based on area to remove small noisy regions
    min_area = 1000  # Adjust this threshold based on the size of your trees
    valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
    
    # Draw contours on the original image (for visualization)
    img_contours = cv2.drawContours(img.copy(), valid_contours, -1, (0, 255, 0), 2)
    
    # Count the number of valid contours (assumed to be trees)
    num_trees = len(valid_contours)
    
    return num_trees, img_contours

# Example usage
image_path = "tree_field_overhead.png"
num_trees, img_with_contours = count_trees(image_path)
print("Number of trees:", num_trees)

# Display the image with contours
cv2.imshow("Image with Contours", img_with_contours)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite('detected_trees.jpg', img_with_contours)