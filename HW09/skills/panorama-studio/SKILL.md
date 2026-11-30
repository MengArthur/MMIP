---
name: panorama-studio
description: 把多張有重疊的照片拼接成全景圖並修整（檢查能否拼接、選擇拼接模式、拼接、裁掉黑邊、調整曝光）。使用者要把照片拼成全景、處理全景圖的黑邊或亮度、或詢問全景投影方式時使用。
---

# Panorama Studio

把同一場景、彼此重疊的多張照片做成一張乾淨的全景圖。所有腳本都在 `scripts/`，用 HW09 根目錄作為工作目錄執行，輸出請放在 `Output/workspace/` 底下。

## 建議流程

1. **確認能不能拼**：相鄰兩張照片最好有 30–60% 的重疊。
   `python scripts/check_overlap.py <img1> <img2> [<img3> ...]`
   會列出每一對相鄰照片的特徵匹配數與 RANSAC 內點數；內點數低於 25 的那一對很可能拼不起來（請參考 `references/troubleshooting.md`）。
2. **選擇模式**：
   - `panorama`：站在原地轉動相機拍的風景（最常見）。
   - `scans`：平面文件、白板、或相機平移拍攝的牆面。
3. **拼接**：
   `python scripts/stitch.py --mode panorama --out Output/workspace/skill/pano.jpg <img1> <img2> ...`
4. **裁掉黑邊**：拼接後四周會有不規則黑邊。
   `python scripts/crop_borders.py <輸入> <輸出>`
5. **（選用）曝光一致化**：照片曝光差異大或整體偏暗時。
   `python scripts/auto_exposure.py <輸入> <輸出>`

## 腳本一覽（本 skill 提供的程式只涵蓋下表）

| 腳本 | 功能 | 參數 |
| :--- | :--- | :--- |
| `check_overlap.py` | 相鄰照片的匹配數、內點數、是否可拼接 | 影像路徑（依拍攝順序） |
| `stitch.py` | OpenCV Stitcher 拼接 | `--mode panorama\|scans --out <檔案> <影像...>` |
| `crop_borders.py` | 裁掉拼接後的黑邊（最大無黑邊矩形） | `<輸入> <輸出>` |
| `auto_exposure.py` | 依平均亮度做 gamma 校正 + CLAHE | `<輸入> <輸出>` |

每個腳本最後一行都會印出一行 JSON（輸出路徑、尺寸等），可直接當作結果。

## 參考文件（需要時再讀）

- `references/troubleshooting.md`：拼接失敗的錯誤碼、原因與處理方式。
- `references/projections.md`：全景常見的投影與特效（圓柱、球面、小行星／兔子洞）的座標轉換公式。

## 注意事項

- 照片請依拍攝順序（由左到右）給。
- 輸入大於 1600 像素時腳本會先縮小再拼接，速度較快且結果幾乎不變。
- 不要對拼接前的照片做裁切或旋轉，會破壞重疊區域的特徵。
