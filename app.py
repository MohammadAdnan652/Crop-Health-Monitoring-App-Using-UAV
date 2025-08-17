import streamlit as st
import os
import tempfile
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

##### ========== HELPER FUNCTIONS ========== #####

def enhance_image(img, strength=1.5, denoise=True):
    if img is None or img.size == 0:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=strength, tileGridSize=(8,8))
    lab[:,:,0] = clahe.apply(lab[:,:,0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if denoise:
        img = cv2.bilateralFilter(img, 9, 75, 75)
    return img

def load_cv2_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img

def compute_exg_mask(img, sensitivity=1.0):
    bgr = img.astype(np.float32)
    b = bgr[:,:,0]; g = bgr[:,:,1]; r = bgr[:,:,2]
    exg = 2 * g - r - b
    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    exg_blur = cv2.GaussianBlur(exg_norm, (5,5), 0)
    otsu_val, _ = cv2.threshold(exg_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adjusted_thresh = int(np.clip(otsu_val / max(1e-6, sensitivity), 0, 255))
    _, mask = cv2.threshold(exg_blur, adjusted_thresh, 255, cv2.THRESH_BINARY)
    return mask

def detect_trees_exg(img, min_area, max_area, sensitivity=1.0):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_g1 = np.array([35, 40, 40])
    upper_g1 = np.array([85, 255, 255])
    lower_g2 = np.array([80, 30, 30])
    upper_g2 = np.array([120, 255, 255])
    mask_hsv = cv2.inRange(hsv, lower_g1, upper_g1) | cv2.inRange(hsv, lower_g2, upper_g2)
    mask_exg = compute_exg_mask(img, sensitivity)
    combined = cv2.bitwise_and(mask_exg, mask_hsv)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_open)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
    dist = cv2.distanceTransform(combined, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    _, sure_fg = cv2.threshold((dist_norm * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    sure_fg = cv2.morphologyEx(sure_fg, cv2.MORPH_OPEN, kernel_open)
    unknown = cv2.subtract(combined, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    watershed_input = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
    cv2.watershed(watershed_input, markers)
    seg = np.zeros_like(combined)
    seg[markers > 1] = 255
    contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area: continue
        mask_cnt = np.zeros(combined.shape, dtype=np.uint8)
        cv2.drawContours(mask_cnt, [cnt], -1, 255, -1)
        green_pixels = cv2.countNonZero(cv2.bitwise_and(mask_hsv, mask_hsv, mask=mask_cnt))
        total_pixels = cv2.countNonZero(mask_cnt)
        green_ratio = (green_pixels / max(1, total_pixels))
        score = 50 + int(green_ratio*40)
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w//2, y + h//2
        detections.append({"contour":cnt, "center":(cx,cy), "area":int(area), "score":int(min(100,score))})
    return detections, combined

##### ========== STREAMLIT STARTS ========== #####

st.set_page_config(page_title="UAV Image Analysis", page_icon="🚁", layout="wide")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "🖼 Image Stitching", "🌳 Tree Counting", "📍 Area Detection", "🦠 Disease Detection", "📊 Object Counting"])

# ---- Home ----
if page == "🏠 Home":
    st.title("🚁 UAV Image Analysis System")
    st.markdown("Smart aerial imagery for precision agriculture, tree counting, crop analytics, and more.")

# ---- Image Stitching ----
elif page == "🖼 Image Stitching":
    st.header("🖼 Image Stitching")
    st.markdown("Combine multiple UAV images into a single panoramic view")
    
    uploaded_files = st.file_uploader(
        "Upload multiple images for stitching",
        type=['jpg', 'jpeg', 'png'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("🔄 Process Image Stitching"):
            with st.spinner("Processing image stitching..."):
                with tempfile.TemporaryDirectory() as temp_dir:
                    image_paths = []
                    for i, uploaded_file in enumerate(uploaded_files):
                        file_path = os.path.join(temp_dir, f"image_{i}.jpg")
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        image_paths.append(file_path)

                    images = []
                    for image_path in image_paths:
                        img = cv2.imread(image_path)
                        if img is not None:
                            images.append(img)
                    
                    if len(images) >= 2:
                        imageStitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
                        imageStitcher.setRegistrationResol(0.6)
                        imageStitcher.setSeamEstimationResol(0.1)
                        imageStitcher.setCompositingResol(1.0)
                        imageStitcher.setPanoConfidenceThresh(1.0)
                        try:
                            imageStitcher.setWaveCorrection(True)
                        except Exception:
                            pass
                        
                        status, stitched_img = imageStitcher.stitch(images)
                        
                        if status == cv2.Stitcher_OK and stitched_img is not None:
                            stitched_img = cv2.copyMakeBorder(stitched_img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, (0,0,0))
                            gray = cv2.cvtColor(stitched_img, cv2.COLOR_BGR2GRAY)
                            thresh_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)[1]

                            contours, _ = cv2.findContours(thresh_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if contours:
                                areaOI = max(contours, key=cv2.contourArea)
                                x, y, w, h = cv2.boundingRect(areaOI)
                                stitched_img = stitched_img[y:y + h, x:x + w]

                            stitched_img_rgb = cv2.cvtColor(stitched_img, cv2.COLOR_BGR2RGB)

                            col1, col2 = st.columns(2)

                            with col1:
                                st.subheader("Input Images")
                                for i, uploaded_file in enumerate(uploaded_files):
                                    image = Image.open(uploaded_file)
                                    st.image(image, caption=f"Image {i+1}", use_column_width=True)

                            with col2:
                                st.subheader("Stitched Result")
                                st.image(stitched_img_rgb, caption="Stitched Panorama", use_column_width=True)

                                if st.button("💾 Save Stitched Image"):
                                    output_path = "processed/stitched_panorama.jpg"
                                    os.makedirs("processed", exist_ok=True)
                                    cv2.imwrite(output_path, stitched_img)
                                    st.success(f"Image saved to {output_path}")
                        else:
                            st.error("Images could not be stitched! Likely not enough keypoints or insufficient overlap.")
                    else:
                        st.error("Please upload at least 2 images for stitching.")
    else:
        st.info("Please upload images for stitching.")



# ---- Tree Counting ----
elif page == "🌳 Tree Counting":
    st.header("🌳 Tree Counting")
    file = st.file_uploader("Upload image", type=["jpg","jpeg","png"])
    if file:
        img = load_cv2_image(file)
        img = enhance_image(img)
        min_area = st.slider("Minimum tree canopy area (px)",200,20000,1200,100)
        max_area = st.slider("Maximum tree canopy area (px)",2000,100000,90000,1000)
        veg_sensitivity = st.slider("Vegetation sensitivity", 0.6, 1.6, 1.0, 0.05)
        if st.button("Count Trees"):
            detections, vegmask = detect_trees_exg(img, min_area, max_area, veg_sensitivity)
            result_img = img.copy()
            for i,d in enumerate(detections):
                clr = (0,255,0) if d["score"]>=90 else (0,255,255) if d["score"]>=80 else (0,165,255)
                cv2.drawContours(result_img, [d['contour']], -1, clr, 2)
                cv2.circle(result_img, d["center"], 6, clr, -1)
                cv2.putText(result_img, f"T{i+1}", (d['center'][0]+6, d['center'][1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, clr, 1)
            st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), caption="Detected Trees", use_column_width=True)
            st.write(f"*Trees detected:* {len(detections)}")
            st.image(vegmask, caption="Vegetation Mask", use_column_width=True)

# ---- Area Detection ----
elif page == "📍 Area Detection":
    st.header("📍 Area Detection")
    file = st.file_uploader("Upload image", type=["jpg","jpeg","png"])
    if file:
        img = load_cv2_image(file)
        img = enhance_image(img)
        st.sidebar.markdown("Area Detection parameters")
        min_area = st.slider("Min area (px)", 1000, 50000, 3000, 500)
        max_area = st.slider("Max area (px)", 20000, 300000, 100000, 5000)
        if st.button("Detect Areas"):
            mask = compute_exg_mask(img, 1.0)
            contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            result_img = img.copy()
            areas_found = 0
            for cnt in contours:
                a = cv2.contourArea(cnt)
                if min_area<=a<=max_area:
                    cv2.drawContours(result_img,[cnt],-1,(255,0,0),3)
                    areas_found += 1
            st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), caption="Detected Areas", use_column_width=True)
            st.write(f"*Areas detected:* {areas_found}")
            st.image(mask, caption="Area Mask", use_column_width=True)

# ---- Disease Detection ----
elif page == "🦠 Disease Detection":
    st.header("🦠 Disease Detection")
    file = st.file_uploader("Upload image", type=["jpg","jpeg","png"])
    if file:
        img = load_cv2_image(file)
        img = enhance_image(img)
        min_area = st.slider("Min disease spot area", 30, 400, 100, 10)
        max_area = st.slider("Max disease spot area", 200, 7000, 1500, 50)
        if st.button("Detect Disease Spots"):
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            # Brown/yellow disease mask, adjust if needed for your crops:
            disease_mask = cv2.inRange(hsv, (10,80,80), (30,255,255))
            contours,_ = cv2.findContours(disease_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            result_img = img.copy()
            count=0
            for cnt in contours:
                a=cv2.contourArea(cnt)
                if min_area<=a<=max_area:
                    cv2.drawContours(result_img,[cnt],-1,(0,0,255),2)
                    count+=1
            st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), caption="Detected Diseased Spots", use_column_width=True)
            st.write(f"*Diseased spots detected:* {count}")
            st.image(disease_mask, caption="Disease Mask", use_column_width=True)

# ---- Object Counting ----
elif page == "📊 Object Counting":
    st.header("📊 Object Counting")
    file = st.file_uploader("Upload image", type=["jpg","jpeg","png"])
    if file:
        img = load_cv2_image(file)
        img = enhance_image(img)
        min_area = st.slider("Min object area (px)",100,20000,1000,100)
        max_area = st.slider("Max object area (px)",2000,80000,20000,1000)
        if st.button("Count Objects"):
            # Generic color (green-ish) object mask, tune for your project
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            obj_mask = cv2.inRange(hsv, (35,40,40), (90,255,255))
            contours,_ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            result_img = img.copy()
            obj_count = 0
            for cnt in contours:
                a = cv2.contourArea(cnt)
                if min_area<=a<=max_area:
                    cv2.drawContours(result_img,[cnt],-1,(0,255,255),2)
                    obj_count += 1
            st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), caption="Detected Objects", use_column_width=True)
            st.write(f"*Objects detected:* {obj_count}")
            st.image(obj_mask, caption="Object Mask", use_column_width=True)
