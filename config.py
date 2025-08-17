p# Configuration file for UAV Image Analysis System

# Application Settings
APP_TITLE = "UAV Image Analysis System"
APP_ICON = "🚁"
PAGE_LAYOUT = "wide"
INITIAL_SIDEBAR_STATE = "expanded"

# File Upload Settings
ALLOWED_IMAGE_TYPES = ['jpg', 'jpeg', 'png']
MAX_FILE_SIZE = 200 * 1024 * 1024  # 200MB

# Image Processing Parameters
DEFAULT_MIN_TREE_AREA = 1000
DEFAULT_MIN_OBJECT_AREA = 2000
DEFAULT_MIN_DISEASE_AREA = 100
DEFAULT_MAX_DISEASE_AREA = 1000

# Color Detection Ranges (HSV)
GREEN_LOWER = [35, 40, 40]
GREEN_UPPER = [85, 255, 255]

DISEASE_LOWER = [0, 50, 50]
DISEASE_UPPER = [10, 255, 255]

# Image Stitching Parameters
STITCHING_BORDER_SIZE = 10
STITCHING_THRESHOLD = 150

# Output Settings
OUTPUT_DIR = "processed"
DEFAULT_OUTPUT_FORMAT = "jpg"

# UI Customization
COLORS = {
    'primary': '#1f77b4',
    'secondary': '#f0f2f6',
    'accent': '#e8f4fd',
    'text': '#666'
}

# Feature Flags
ENABLE_IMAGE_STITCHING = True
ENABLE_TREE_COUNTING = True
ENABLE_AREA_DETECTION = True
ENABLE_DISEASE_DETECTION = True
ENABLE_OBJECT_COUNTING = True
ENABLE_DASHBOARD = True
