# Claude Code 測試 Agent Skills 的過程紀錄

- **Agent**：Claude Code（Claude 桌面版 Code 分頁，模型 Claude Opus 5.5），2026-11-30
- **設定**：在 `HW09/` 開啟新的工作階段；兩個 skill 放在 `HW09/.claude/skills/`，Claude Code 啟動時會自動發現它們
- **結果**：兩個任務都完成，共 18 輪；產生的檔案在 `Output/claude_code_test/`

以下是從該工作階段的紀錄節錄的內容：工具呼叫的順序，以及 skill 腳本原封不動的 JSON 輸出。

## 給 Claude Code 的任務

> 任務 1：用 panorama-studio skill 檢查 Data/stitch 裡哪些照片可以拼接，把可以拼的拼成全景並裁掉黑邊，輸出到 Output/claude_code_test/。
> 任務 2：用 visual-report skill 把 Data/stitch 的 boat1.jpg、boat2.jpg、boat3.jpg 整理成一份 HTML 報告，輸出到 Output/claude_code_test/report.html。
> 限制：只能在 `Output/claude_code_test/` 底下新增檔案。

## 任務 1：panorama-studio

1. **呼叫 `Skill` 工具**：系統載入 `.claude/skills/panorama-studio/SKILL.md`（Level 2），紀錄中出現 `Base directory for this skill: …\HW09\.claude\skills\panorama-studio` 與 SKILL.md 全文。
2. **執行 `check_overlap.py`**（Level 3 腳本），四張照片都放進去：
   ```json
   {"pairs": [{"pair": ["Data/stitch/boat1.jpg", "Data/stitch/boat2.jpg"], "matches": 340, "inliers": 320, "stitchable": true}, {"pair": ["Data/stitch/boat2.jpg", "Data/stitch/boat3.jpg"], "matches": 597, "inliers": 515, "stitchable": true}, {"pair": ["Data/stitch/boat3.jpg", "Data/stitch/newspaper1.jpg"], "matches": 7, "inliers": 0, "stitchable": false}], "all_stitchable": false}
   ```
3. **讀 `references/troubleshooting.md`**（Level 3 參考文件）。Claude Code 的說明：「newspaper1 跟 boat3 的內點數是 0（低於 25），SKILL.md 說遇到這種情況要參考 `references/troubleshooting.md`，所以先讀它。」接著依文件中 `ERR_NEED_MORE_IMGS` 的建議移除無關照片。
4. **執行 `stitch.py --mode panorama`**（boat1–3；船塢是原地轉動相機拍的，所以選 panorama）：
   ```json
   {"ok": true, "output": "Output/claude_code_test/pano.jpg", "width": 2541, "height": 1064, "mode": "panorama", "n_inputs": 3}
   ```
5. **執行 `crop_borders.py`**：
   ```json
   {"ok": true, "output": "Output/claude_code_test/pano_cropped.jpg", "width": 2531, "height": 986, "kept_ratio": 0.923}
   ```
6. **看圖檢查結果**：Claude Code 判斷三張照片曝光一致，所以沒有執行選用的 `auto_exposure.py`。它也指出裁邊後四個角落還有幾個像素寬的黑色三角。

## 任務 2：visual-report

1. **呼叫 `Skill` 工具**：載入 `visual-report/SKILL.md`。
2. **讀 `references/style.md`**：依其中「`<這是什麼>（寬×高）：<怎麼來的>`」的格式寫圖說，也依建議確認照片中沒有可辨識的人臉或車牌。
3. **讀出三張照片的尺寸**（3888×2592），並做一張縮圖拼貼，確認每張圖說描述的內容正確。
4. **執行 `make_report.py`**：3 張照片、3 個步驟、1 段結論：
   ```json
   {"ok": true, "output": "Output/claude_code_test/report.html", "n_images": 3, "missing": [], "kb": 266.8}
   ```

## 觀察

- **Skill 的選擇與載入**：Claude Code 依任務敘述呼叫 `Skill` 工具，系統自動載入對應的 SKILL.md（Level 2）。
- **按需讀取**：它只在需要時讀參考文件。拼接遇到 WEAK 時才讀 `troubleshooting.md`；不需要投影特效，就沒有讀 `projections.md`。
- **只看腳本的輸出**：它只讀腳本印出的 JSON，沒有把腳本原始碼讀進脈絡（Level 3：腳本的程式碼不佔 token）。
- **輸出位置**：兩份 SKILL.md 都寫輸出放在 `Output/workspace/`，但任務限制只能寫 `Output/claude_code_test/`。Claude Code 依使用者的限制調整路徑，並在回報中說明了這個差異。
