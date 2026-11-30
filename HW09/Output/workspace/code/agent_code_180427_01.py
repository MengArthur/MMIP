# purpose: 計算 boat1.jpg 中天空區域的像素百分比
import cv2
import numpy as np

img_path = 'Data/stitch/boat1.jpg'
img = cv2.imread(img_path)
if img is None:
    print(f'Error loading {img_path}')
else:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 定義藍色天空與白雲的 HSV 範圍
    # 藍色範圍
    lower_blue = np.array([90, 40, 50])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # 白色雲朵範圍 (低飽和度、高亮度)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 50, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
    # 合併天空遮罩
    mask_sky = cv2.bitwise_or(mask_blue, mask_white)
    
    total_pixels = img.shape[0] * img.shape[1]
    sky_pixels = np.count_nonzero(mask_sky)
    percentage = (sky_pixels / total_pixels) * 100
    
    print(f'Total pixels: {total_pixels}')
    print(f'Sky pixels: {sky_pixels}')
    print(f'Sky percentage: {percentage:.2f}%')
