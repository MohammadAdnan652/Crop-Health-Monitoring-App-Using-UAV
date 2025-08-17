# Enhanced Configuration for UAV Image Analysis System
# Optimized parameters for maximum accuracy

# Image Enhancement Settings
ENHANCEMENT_CONFIG = {
    'clahe_clip_limit': 2.0,
    'clahe_tile_size': (8, 8),
    'bilateral_d': 9,
    'bilateral_sigma_color': 75,
    'bilateral_sigma_space': 75,
    'gaussian_blur_kernel': (5, 5),
    'median_blur_kernel': 5
}

# Tree Detection Settings
TREE_DETECTION_CONFIG = {
    'min_circularity': 0.1,
    'max_circularity': 0.9,
    'min_aspect_ratio': 0.2,
    'max_aspect_ratio': 5.0,
    'edge_canny_low': 50,
    'edge_canny_high': 150,
    'adaptive_thresh_block_size': 15,
    'adaptive_thresh_c': 2,
    'morph_kernel_size': 3
}

# Area Detection Settings
AREA_DETECTION_CONFIG = {
    'threshold_levels': [100, 127, 150],
    'adaptive_block_size': 21,
    'adaptive_c': 5,
    'min_compactness': 0.01,
    'morph_open_kernel': 3,
    'morph_close_kernel': 7
}

# Disease Detection Settings
DISEASE_DETECTION_CONFIG = {
    'primary_hue_range': (10, 25),  # Brown/Yellow
    'secondary_hue_range': (0, 15),  # Red/Orange
    'min_saturation': 100,
    'min_value': 100,
    'lab_lower': [0, 120, 120],
    'lab_upper': [255, 255, 255],
    'min_circularity': 0.1,
    'max_circularity': 0.8
}

# Object Counting Settings
OBJECT_COUNTING_CONFIG = {
    'primary_green_range': (35, 85),
    'secondary_green_range': (85, 120),
    'lab_green_lower': [0, 100, 0],
    'lab_green_upper': [255, 255, 255],
    'min_circularity': 0.1,
    'max_circularity': 0.9,
    'min_aspect_ratio': 0.2,
    'max_aspect_ratio': 5.0
}

# Image Stitching Settings
STITCHING_CONFIG = {
    'registration_resol': 0.6,
    'seam_estimation_resol': 0.1,
    'compositing_resol': 1.0,
    'pano_confidence_thresh': 1.0,
    'wave_correct_kind': 'HORIZ',
    'wave_correct_limit': 3.14,
    'border_size': 20
}

# Confidence Calculation Settings
CONFIDENCE_CONFIG = {
    'base_confidence': 60,
    'count_factor_multiplier': 2,
    'count_factor_cap': 20,
    'coverage_factor_multiplier': 100,
    'max_confidence': 95
}

# Performance Settings
PERFORMANCE_CONFIG = {
    'max_image_size': (4000, 4000),  # Max dimensions for processing
    'enable_multithreading': True,
    'cache_size': 100,  # Number of processed images to cache
    'enable_gpu_acceleration': False  # Set to True if CUDA is available
}
