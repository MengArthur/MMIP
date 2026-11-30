import cv2
import numpy as np

# 讀取裁切後全景圖
pano = cv2.imread('Output/workspace/pano_cropped.jpg')
H, W = pano.shape[:2]

# 決定小行星輸出尺寸 S
S = 1600
cx, cy = S / 2.0, S / 2.0
R = S / 2.0

# 建立網格
y_indices, x_indices = np.indices((S, S), dtype=np.float32)
dx = x_indices - cx
dy = y_indices - cy
r = np.sqrt(dx**2 + dy**2)
theta = np.arctan2(dy, dx)

# 對應到全景的 u, v
u = (theta + np.pi) / (2 * np.pi) * (W - 1)
v = (1.0 - np.clip(r / R, 0.0, 1.0)) * (H - 1)

# 使用 cv2.remap
map_x = u.astype(np.float32)
map_y = v.astype(np.float32)

little_planet = cv2.remap(pano, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

# 把圓圈之外的部分設為白色（或透明，這裡用白色背景）
mask = r <= R
# 讓圓外為白色
little_planet[~mask] = [255, 255, 255]

output_path = 'Output/workspace/little_planet.jpg'
cv2.imwrite(output_path, little_planet)
print(f"Little planet saved to {output_path}, size={S}x{S}")
