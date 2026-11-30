# 國立陽明交通大學 多模態影像資料處理 (MMIP) 作業九技術報告
## Function Calling、Agent Skills、Dynamic Code Generation：多模態 ReAct AI Agent

- **學生**：林孟霆（`315833033`）
- **規範依據**：課程投影片 `多模態影像資料處理（MMIP）第十二堂_Function Calling、Agent Skills、Dynamic Code Generation` 第 98–100 頁
- **配分**：作業一（基礎 20 + 進階 10）、作業二（基礎 20 + 進階 20）、作業三（基礎 20 + 進階 10）
- **模型**：`gemini-3.5-flash-lite`（商用 API，主要的 agent 大腦）、`Qwen3-4B-Instruct-2507`（開源，第二個 LLM）、Whisper large-v3-turbo（語音辨識）
- **執行**：實驗室伺服器 RTX 2080 Ti（Ubuntu 24.04），2026-11-30；以 `jupyter nbconvert --execute` 執行整份 Notebook

> [!NOTE]
> **給助教的導覽**：
> - **文字報告**：本 `README.md`。
> - **執行紀錄**：`HW09_notebook_executed.ipynb`（伺服器實際執行、含所有輸出，報告數字都來自這次執行）；`HW09_notebook.ipynb` 是同一份程式的乾淨版本，可在 Colab 或伺服器重跑。
> - **截圖**：`figures/functions/`（11 個函數的實際呼叫與回傳內容）、`figures/runs/`（agent 每一次執行的 ReAct 過程）。
> - **結果檔**：`Output/`：作業一 24 次執行在 `hw1_runs/`，作業二、三在 `hw2_*.json`、`hw3_*.json`，agent 產生的影像、語音、程式、報告在 `workspace/`。
> - **Agent Skills**：`skills/panorama-studio/`、`skills/visual-report/`。
> - **AI 協作紀錄**：`AI/AI_collaboration_log.md`。

### 評分項目對照表

| 題目（配分） | 規範要求 | 本作業做法與主要結果 | 文字 | 截圖 / 結果檔 |
| :--- | :--- | :--- | :--- | :--- |
| 作業一 基礎（5） | 設計 5 個 Function，呼叫並截圖回傳內容，說明用途 | 天氣、維基百科、匯率、計算機、筆記，全部使用免費公開 API | [1-1](#1-1-五個函數) | `figures/functions/01–05_*.png` |
| 作業一 基礎（5） | ≥ 2 個任務，各需 ≥ 2 個 Function，5 個都要用到 | T1 天氣比較（3 個函數）、T2 高度與門票（3 個函數），合計用到全部 5 個 | [1-2](#1-2-兩個任務) | `Code/hw1.py` |
| 作業一 基礎（10） | 基於 ReAct、讓系統知道 5 個 Function，同一任務至少換兩種方式提問 | 每個任務各有「明確」與「口語」兩種問法；Gemini zero-shot **4/4 成功** | [1-3](#1-3-react-與兩種問法) | `Output/hw1_runs/gemini__zero_shot__*.json`、`figures/runs/hw1_gemini__zero_shot__T1A.png`（明確）、`…T1B.png`（口語） |
| 作業一 進階（5） | 第二個 LLM × 3 種 Prompting，討論 6 種測試 | Gemini / Qwen3-4B × zero-shot / few-shot / TRIPO，每種測試 4 題，共 24 次執行 | [1-4](#1-4-進階第二個-llm--三種-prompting) | `Output/hw1_runs/` |
| 作業一 進階（5） | 展開一次任務的 ReAct 流程 | Gemini + TRIPO 回答口語問法 T1B，逐步列出模型原始輸出與 Observation | [1-5](#1-5-進階展開一次-react-流程) | Notebook 1-5 |
| 作業二 基礎（3） | ≥ 3 個影像處理 Function，呼叫並截圖，說明用途 | `analyze_image`、`edit_image`、`stitch_images` | [2-1](#2-1-三個影像處理函數) | `figures/functions/06–08_*.png` |
| 作業二 基礎（7） | 8 個 Function，具備 Image Stitching 能力 | 資料夾混入一張無關照片；agent 先檢查重疊、排除它，再拼接、裁黑邊（5 項檢查全過） | [2-2](#2-2-八個函數image-stitching) | `figures/runs/hw2_stitching.png` |
| 作業二 基礎（10） | 加入取得照片的函數，完成指定的影像處理任務 | `fetch_photo`（Wikimedia Commons）→ 分析曝光 → 提亮、增強對比、銳化 → 前後對照圖 | [2-3](#2-3-九個函數上網取得照片--影像處理) | `figures/runs/hw2_photo.png` |
| 作業二 進階（10） | 加入 Cache，證明有無的差別（速度、表現） | 兩層快取（LLM 回覆 + 函數結果）：第 2 次 **25.5 s → 0.00 s、0 次 LLM 呼叫**，答案與輸出影像完全一致；無快取時兩次答案不同、其中一次失敗 | [2-4](#2-4-進階快取cache) | `Output/hw2_cache_experiment.json` |
| 作業二 進階（10） | 加入 TTS 與 STT，以對話方式進行 | 第 10、11 個函數：gTTS + Whisper；3 輪語音對話，辨識錯誤率 0%，第 3 輪靠對話歷史找到上一輪的照片 | [2-5](#2-5-進階語音對話tts--stt) | `figures/runs/hw2_voice.png`、`Output/workspace/audio/` |
| 作業三 基礎（6） | 設計 2 個 Agent Skills，用商用 / 開源 AI Agent 測試並說明用途 | `panorama-studio`、`visual-report`（Agent Skills 格式）；在 Claude Code（商用）上測試：指定 skill 的 2 個任務都完成；任務不提 skill 名稱時，它只靠描述就自行選用兩個 skill；本作業的 agent 也使用它們 | [3-1](#3-1-兩個-agent-skills)、[3-2](#3-2-以商用-ai-agentclaude-code測試) | `skills/`、`figures/claude_code/`、`Output/claude_code_test/` |
| 作業三 基礎（4） | 設計一個需要 ≥ 1 個 Agent Skill 的影像處理任務 | 全景 → 小行星效果 → HTML 成果報告，用到兩個 skill | [3-3](#3-3-影像任務skill--自行撰寫程式碼) | `figures/runs/hw3_MAIN.png` |
| 作業三 基礎（10） | 讀完 Skill 後發現沒有合適程式碼，只能自己寫 | `panorama-studio` 只附了小行星的公式、沒有程式；agent 讀完參考文件後自己寫 `cv2.remap` 程式 | [3-3](#3-3-影像任務skill--自行撰寫程式碼) | `Output/workspace/code/`、`little_planet.jpg` |
| 作業三 進階（5） | 展開 ReAct，證明每次決策都是從「2 個 Skill、11 個 Function、自行撰寫」中選擇 | 每一步都要宣告 `Decision`；4 個任務的最佳動作各不相同，agent 的選擇跟著任務變（有宣告的 15 步中，宣告與實際動作全部一致） | [3-4](#3-4-進階每一步的決策) | `Output/hw3_*.json`、`figures/runs/hw3_*.png` |
| 作業三 進階（5） | 填寫期末報告的想法 | 已於 2026/12/1 14:00 前填寫表單 | [3-5](#3-5-期末報告想法) | — |

---

## 目錄結構

```text
HW09/
├── HW09_notebook.ipynb            # Notebook（Colab 或伺服器）
├── HW09_notebook_executed.ipynb   # 伺服器實際執行的版本（含輸出）
├── HW09_main.py                   # 命令列版本：python HW09_main.py [--parts 1 2 3] [--ui]
├── requirements.txt
├── Code/
│   ├── agent.py          # ReAct 迴圈、三種 Prompting、解析、Decision 紀錄
│   ├── registry.py       # Function 的定義、參數驗證、執行與 Observation
│   ├── tools_basic.py    # 作業一的 5 個函數
│   ├── tools_image.py    # 作業二的 3 個影像函數 + fetch_photo
│   ├── speech.py         # text_to_speech、speech_to_text
│   ├── skills.py         # Agent Skills 的按需載入（Level 1–3）與 write_and_run_python
│   ├── llm.py            # GeminiLLM、QwenLLM（同一介面）
│   ├── cache.py          # LLM 回覆快取與函數結果快取
│   ├── hw1.py / hw2.py / hw3.py   # 三份作業的實驗與自動檢查
│   ├── report.py         # 函數示範、ReAct 過程的呈現
│   ├── ui.py             # Gradio：函數測試、AI Agent、語音對話、執行紀錄
│   └── prepare_data.py   # 下載拼接用的測試照片
├── skills/
│   ├── panorama-studio/  # SKILL.md、scripts/（4 支）、references/（2 份）
│   └── visual-report/    # SKILL.md、scripts/make_report.py、references/style.md
├── Data/                 # stitch/（OpenCV 拼接測試照片 + 1 張無關照片）、audio/（STT 範例）
├── Output/               # 所有執行結果
├── figures/              # functions/、runs/、claude_code/ 截圖
└── AI/AI_collaboration_log.md
```

---

## 系統設計：ReAct agent

依投影片第 13 頁的迴圈實作（`Code/agent.py`）：

```text
初始化模型、動作空間與任務
while 尚未得到 Final Answer 且未達步數上限：
    輸出 = LLM(對話)                 # Thought + Action + Action Input，或 Thought + Final Answer
    Observation = 執行(Action)        # 函數 / skill / 自己寫的程式；錯誤也是 Observation
    對話 += [輸出, "Observation: ..."]
```

- **純文字協定**：兩個 LLM 看到的是同一份提示詞，都不使用廠商的 function-calling API，所以比較的是模型與 Prompting 本身。
- **動作空間就是提示詞裡的函數清單**：每個函數都有名稱、用途、型別化參數（`Code/registry.py`）。模型寫的參數會先驗證，錯誤會以 Observation 回傳給模型，由它自行修正。
- **寫回對話的內容**：只把實際執行的那一個 Action 寫回對話。模型若一次寫出好幾步或自己編 Observation，多出來的部分不會汙染之後的脈絡。
- **自動檢查**：每次執行都依它自己的 Observation 計算檢查項目，例如「溫差數字是否等於兩地明天最高溫的差」，不靠人工判斷。

---

## 作業一：LLM AI Agent

### 1-1 五個函數

每個函數都用介面實際呼叫一次，截圖在 `figures/functions/`。

| # | 函數 | 用途 | 資料來源 |
| ---: | :--- | :--- | :--- |
| 1 | `get_weather(city, days)` | 城市未來 1–7 天的天氣、最高 / 最低溫、降雨機率 | Open-Meteo（地名查詢 + 預報） |
| 2 | `search_wikipedia(query, lang)` | 維基百科條目摘要（事實、數據）；條目名稱不對時改用全文搜尋 | Wikipedia REST API |
| 3 | `convert_currency(amount, from, to)` | 依當日匯率換算金額 | ExchangeRate-API 開放端點 |
| 4 | `calculate(expression)` | 精確計算運算式，避免 LLM 心算錯誤；用 AST 白名單，不用 `eval` | 本地 |
| 5 | `manage_notes(action, title, content)` | 儲存 / 列出 / 讀取筆記，讓 agent 能保存結果給之後的對話用 | 本地 JSON |

| `get_weather` | `search_wikipedia` |
| :---: | :---: |
| ![get_weather](figures/functions/01_get_weather.png) | ![search_wikipedia](figures/functions/02_search_wikipedia.png) |
| `convert_currency` | `calculate` |
| ![convert_currency](figures/functions/03_convert_currency.png) | ![calculate](figures/functions/04_calculate.png) |
| `manage_notes` | |
| ![manage_notes](figures/functions/05_manage_notes.png) | |

### 1-2 兩個任務

| 任務 | 需要的函數 | A：明確問法 | B：口語問法 |
| :--- | :--- | :--- | :--- |
| T1 | `get_weather`、`calculate`、`manage_notes` | 請查詢京都和大阪未來兩天的天氣預報，計算兩地「明天」的最高溫相差幾度，並把比較結果存成標題為「京阪天氣」的筆記。 | 下禮拜要去關西玩，京都跟大阪明天哪邊比較熱？差幾度？順便幫我記下來，之後要看。 |
| T2 | `search_wikipedia`、`calculate`、`convert_currency` | 請用維基百科查詢台北101與東京晴空塔的高度，計算晴空塔比台北101高幾公尺，再把晴空塔天望甲板的門票 2,100 日圓換算成新台幣。 | 台北101跟晴空塔哪個比較高、差多少？另外晴空塔門票 2100 日圓大概是台幣多少？ |

兩個任務合計用到全部 5 個函數。B 問法沒有說要查哪裡、用什麼方法，要由 agent 自己推斷步驟，例如「記下來」要對應到 `manage_notes`。

**自動檢查（全部通過才算成功）**
- T1：兩地都查到「明天」的天氣；回答中的溫差等於兩地明天最高溫的差（±0.1）；筆記檔裡有存檔。
- T2：查到 508 m 與 634 m；回答中有 126 m；門票換算等於 `convert_currency` 的結果（±1%）。

所有執行共用同一份函數快取，因此 24 次執行看到的天氣預報與匯率完全相同，比較的只是 LLM 與 Prompting。

### 1-3 ReAct 與兩種問法

Gemini + zero-shot ReAct，系統提示中列出 5 個函數：

| 任務 | 成功 | 步數 | 使用的函數 | 秒數 |
| :--- | :---: | ---: | :--- | ---: |
| T1A 明確 | ✅ | 5 | get_weather → get_weather → calculate → manage_notes | 25.2 |
| T1B 口語 | ✅ | 5 | get_weather → get_weather → calculate → manage_notes | 30.0 |
| T2A 明確 | ✅ | 5 | search_wikipedia → search_wikipedia → calculate → convert_currency | 30.1 |
| T2B 口語 | ✅ | 5 | search_wikipedia → search_wikipedia → calculate → convert_currency | 30.1 |

兩種問法的行動序列完全相同，口語問法裡沒有明說的步驟（查兩地、用計算機、存筆記）agent 都自己補上了。

| T1A 明確問法 | T1B 口語問法 |
| :---: | :---: |
| ![T1A](figures/runs/hw1_gemini__zero_shot__T1A.png) | ![T1B](figures/runs/hw1_gemini__zero_shot__T1B.png) |

### 1-4 進階：第二個 LLM × 三種 Prompting

- **LLM**：Gemini（`gemini-3.5-flash-lite`，商用 API）、Qwen3-4B-Instruct-2507（開源，在 2080 Ti 上以 FP16 執行）
- **Prompting**：
  - **zero-shot ReAct**：只有格式、規則與函數清單（系統提示 1,217 字元）。
  - **few-shot ReAct**：多附一段另一個問題（札幌天氣 + 外套換算）的完整 Thought / Action / Observation 示範（2,059 字元）。
  - **TRIPO**：投影片第 20 頁的「任務 / 角色 / 互動 / 參數 / 輸出」結構，加上函數使用技巧，例如「城市用英文名稱」「days=2 時第 2 筆是明天」（1,685 字元）。
- 每種測試都跑同樣的 4 題（T1A、T1B、T2A、T2B）。

| LLM | Prompting | 成功率 | 平均得分 | 平均步數 | Gemini 空白回覆（步） | 函數錯誤 | 平均 input tokens | 平均 output tokens | 平均秒數 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini | zero-shot | **100%** | 1.00 | **5.0** | 0 | 0 | **5,632** | 595 | 28.8 |
| Gemini | few-shot | **100%** | 1.00 | 6.5 | 6 | 0 | 14,923 | 469 | 58.8 |
| Gemini | TRIPO | 75% | 0.92 | 7.3 | 10 | 0 | 17,744 | 678 | 89.3 |
| Qwen3-4B | zero-shot | 75% | 0.83 | 4.5 | — | 2 | 4,807 | 448 | 40.7 |
| Qwen3-4B | few-shot | **100%** | 1.00 | 4.5 | — | 2 | 6,876 | 435 | **17.2** |
| Qwen3-4B | TRIPO | 75% | 0.92 | 4.5 | — | **0** | 6,625 | 600 | 21.8 |

每一次執行的明細見 Notebook 1-4 或 `Output/hw1_runs/`。

**討論**

1. **最好的組合因模型而異**：Gemini 用最短的 zero-shot 就 4/4 成功，而且最省；Qwen3-4B 則是 few-shot 才 4/4 成功。
2. **Qwen 的失敗都卡在同一點：「明天」是 daily 的第幾筆。**
   - zero-shot 與 TRIPO 在口語問法 T1B 都把今天（11/30）的氣溫當成明天回答，溫差寫成 0.5°C，正確是 0.3°C；zero-shot 甚至只查了 `days=1`。
   - few-shot 的示範裡剛好有「days=2 的第 2 筆是明天」的用法，Qwen 照著做就答對了。
   - TRIPO 的使用技巧裡其實也寫了這一點，但 Qwen 在口語問法下沒有照做。對小模型來說，完整的示範比文字說明更有效。
3. **TRIPO 的使用技巧消除了 Qwen 的函數錯誤**：zero-shot 與 few-shot 都先用中文「大阪」查天氣，地名服務找不到才改用英文（各 2 次函數錯誤）。TRIPO 寫明「城市用英文名稱」後，這類錯誤變成 0。
   - 這其實也是函數說明本身的問題：`get_weather` 的參數說明寫「中文或英文皆可（例如 Kyoto、台北）」，但實際上 Open-Meteo 的地名服務查得到「京都」，查不到「台北」「臺北」「大阪」。
   - 報告裡所有 `get_weather` 的函數錯誤都是這個原因造成的（Qwen 4 次、語音第 1 輪、作業三 P1）。TRIPO 的技巧等於修正了函數說明。
   - 為了讓程式碼和這次執行的提示詞一致，說明文字沒有改動；正確的修法是改寫說明，或讓函數查不到時自動改用英文名稱查詢。
4. **Qwen 從不使用 `calculate`**：12 次執行都自己心算，雖然規則寫了「計算請用函數」。這次心算都對（126 m、0.3°C），但遇到複雜運算就有風險。Gemini 每次都會用 `calculate`。
5. **Gemini 的 few-shot 與 TRIPO 變慢、變貴，主要是 API 回傳空白（`MALFORMED_RESPONSE`）造成的**。
   - few-shot 與 TRIPO 的執行中，Gemini 有不少回應的 `finish_reason` 是 `MALFORMED_RESPONSE`：API 判定模型產生的回應格式錯誤，所以不回傳任何文字。
   - 程式遇到空白會自動重試兩次（先不帶 stop 字串，再提高溫度）。仍然空白時，就把「LLM 回傳空白」當成 Observation，讓 agent 下一步重來。
   - 統計：few-shot 40 次 API 呼叫中 20 次、TRIPO 52 次中 33 次是 `MALFORMED_RESPONSE`；zero-shot 的 20 次呼叫都沒有空白回覆。
   - TRIPO 的 T1A 共有 6 步空白（第 2–6 步連續 5 步、第 8 步 1 步）。4 個函數其實都做完了，筆記也存了，但在輸出 Final Answer 前就用完 10 步上限而失敗。這是 Gemini 唯一的失敗。
   - 我們不知道這個 API 行為的確切原因，只觀察到它只出現在提示詞較長、含示範或使用技巧的設定。實際影響是 token 多 2.6–3.2 倍、時間多 2–3 倍。
6. **速度**：Gemini 的時間包含免費額度每分鐘 10 次的限速（每次呼叫至少間隔 6 秒）。Qwen 在 2080 Ti 上大多每步 3–5 秒；zero-shot 的平均較高，是因為第一次執行包含載入模型（T1A 107 秒）。

**結論**：要選擇 Prompting 技巧，應該連同模型一起測。強模型用精簡的 zero-shot 最穩、最省；小模型需要完整的示範（few-shot）才會照正確的方式使用函數。

### 1-5 進階：展開一次 ReAct 流程

以 **Gemini + TRIPO 回答口語問法 T1B**（「京都跟大阪明天哪邊比較熱？差幾度？順便幫我記下來」）為例，逐步整理如下。Notebook 1-5 列出完整的原始輸出，執行過程截圖見 `figures/runs/hw1_gemini__tripo__T1B.png`。

| 步 | Thought（摘要） | Action / Action Input | Observation（摘要） |
| ---: | :--- | :--- | :--- |
| 1 | 拆解任務：查京都、查大阪、算溫差、存筆記；先查京都，`days=2` | `get_weather {"city": "Kyoto", "days": 2}` | 12/01：局部多雲，最高 18.4°C |
| 2 | 京都明天最高 18.4°C，接著查大阪 | `get_weather {"city": "Osaka", "days": 2}` | 12/01：局部多雲，最高 18.1°C |
| 3 | 京都比較熱，用計算機算差 | `calculate {"expression": "18.4 - 18.1"}` | `0.3` |
| 4 | 使用者要「記下來」→ `manage_notes` save | `manage_notes {"action": "save", "title": "京都與大阪明天氣溫比較", ...}` | 已存檔 |
| 5 | 資訊齊全、筆記已存 | **Final Answer**：明天京都較熱（18.4°C vs 18.1°C），相差 0.3°C，已存成筆記 | — |

**這個例子展示了 ReAct 的幾個重點**
- **Reason → Act**：第 1 步先把口語需求拆成 4 個子目標，「記下來」被對應到 `manage_notes`。
- **Observation 影響下一步**：第 2、3 步的推理直接引用上一步回傳的數字（18.4、18.1），而不是模型自己編的。
- **遵守規則**：雖然 18.4 − 18.1 很簡單，仍照規則用 `calculate`，避免心算錯誤。
- **終止條件**：子目標都完成後才輸出 Final Answer，並附上資料來源與筆記位置。

---

## 作業二：多模態 AI Agent

### 2-1 三個影像處理函數

| # | 函數 | 用途 |
| ---: | :--- | :--- |
| 6 | `analyze_image(path, compare_with)` | 尺寸、亮度（曝光判斷）、對比、清晰度（Laplacian 變異數）、主色（K-means）、ORB 特徵點數；給 `compare_with` 時用 ORB 匹配 + RANSAC 單應性估計兩張照片的重疊（內點數、能否拼接） |
| 7 | `edit_image(path, operations, make_comparison)` | 依序套用操作：`auto_enhance`、`gamma`、`clahe`、`sharpen`、`denoise`、`crop_borders`、`resize`、`rotate`、`grayscale`、`edges`；可另存處理前後對照圖 |
| 8 | `stitch_images(paths, mode)` | OpenCV Stitcher 拼接；`panorama` 用於轉動相機拍的風景，`scans` 用於平面文件；失敗時把錯誤碼翻成可行動的說明 |

| `analyze_image` | `edit_image` | `stitch_images` |
| :---: | :---: | :---: |
| ![analyze](figures/functions/06_analyze_image.png) | ![edit](figures/functions/07_edit_image.png) | ![stitch](figures/functions/08_stitch_images.png) |

`crop_borders` 只把「和影像邊緣相連」的黑色區域當成黑邊。第一版把水面倒影中很暗的像素也當成黑邊，整片水面都被裁掉；修正後保留 92% 的畫面。

### 2-2 八個函數：Image Stitching

agent 知道 8 個函數：作業一的 5 個加上 3 個影像函數。測試資料用 OpenCV 官方的拼接測試照片 `boat1–3`，再混入一張無關的報紙照片 `newspaper1.jpg`，看 agent 會不會自己發現。

> 任務：Data/stitch/ 資料夾裡有 4 張照片：boat1.jpg、boat2.jpg、boat3.jpg、newspaper1.jpg。請把能拼在一起的照片拼成一張全景圖（不能拼的請排除並說明原因），去掉四周的黑邊，最後告訴我輸出檔案的路徑與尺寸。

| 步 | Action | Observation 的關鍵內容 |
| ---: | :--- | :--- |
| 1 | `analyze_image` boat1 vs boat2 | 內點 370 → 可拼接 |
| 2 | （Gemini 回傳空白，自動略過） | — |
| 3 | `analyze_image` boat2 vs boat3 | 內點 590 → 可拼接 |
| 4 | `analyze_image` boat3 vs newspaper1 | 內點 6 → **不可拼接** |
| 5 | `stitch_images` boat1–3，panorama | 1903×798，黑邊 3.9% |
| 6 | `edit_image` `crop_borders` | 1895×739，黑邊 0.3% |
| 7 | `manage_notes` 存下結果 | — |
| 8 | Final Answer | 說明排除報紙照片的原因（內點只有 6）、輸出路徑與尺寸 |

5 項自動檢查全部通過：拼接成功、排除不相關照片、三張船都用上、已裁黑邊、回報輸出路徑。

| 拼接後（裁黑邊前） | 裁黑邊後 |
| :---: | :---: |
| ![pano](Output/workspace/images/boat_panorama_73de4b.jpg) | ![pano crop](Output/workspace/images/boat_panorama_73de4b_edit_b948da.jpg) |

完整過程截圖：`figures/runs/hw2_stitching.png`。這次重跑時函數結果來自函數快取（6 次函數呼叫中 5 次命中），所以標示「快取」。快取的內容就是第一次執行時同一組參數算出的結果。

### 2-3 九個函數：上網取得照片 + 影像處理

第 9 個函數 `fetch_photo(query, n)` 會在 Wikimedia Commons 搜尋自由授權的照片並下載，同時回傳標題、作者與授權，方便標示出處。

> 任務：幫我上網找一張台北 101 夜景的照片，分析它的曝光和清晰度；如果偏暗就提亮並增強對比，再稍微銳化，輸出處理前後的對照圖，並告訴我調整前後的亮度與對比數值。

`fetch_photo` 的呼叫與回傳內容：

![fetch_photo](figures/functions/09_fetch_photo.png)

agent 的流程是 `fetch_photo` → `analyze_image` → `edit_image(["auto_enhance", "sharpen"], make_comparison=true)` → Final Answer，共 4 步、24 秒。

- 照片：[Taipei 101 Night View.jpg](https://commons.wikimedia.org/wiki/File:Taipei_101_Night_View.jpg)，作者 Kenneth Lee，授權 CC BY-SA 2.0。
- 分析結果亮度 59.0，判定為「偏暗」，因此執行提亮。
- 調整前後：亮度 59.0 → 118.3、對比 28.3 → 36.6、清晰度 1,449 → 4,484。

![taipei 101 before after](Output/workspace/images/f0495be05a0e_compare_a5cee6.jpg)

### 2-4 進階：快取（Cache）

**設計**（`Code/cache.py`，兩層、都存在磁碟上，Colab 或伺服器重啟後仍有效）
- **LLM 回覆快取**：key 是（模型、完整訊息、stop 字串）。ReAct 迴圈裡同一個位置的同一份對話，直接取用存下的回覆；空白回覆不存。
- **函數結果快取**：key 是（函數名稱、參數、輸入檔案內容的 SHA1）。輸入檔案內容改變就會重算；結果引用的輸出檔不存在時也會重算。只對可重現或耗時的函數開啟，例如下載照片、拼接、語音辨識。

**實驗**：同一個問題（2-3 的任務）在兩種設定下各連續問 2 次。

| 設定 | 第幾次 | 總秒數 | 實際呼叫 LLM | 實際 input tokens | LLM 快取命中 | 函數快取命中 | 成功 | Final Answer 與第 1 次相同 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 無快取 | 1 | 19.15 | 4 | 7,610 | 0 | 0 | ❌ | — |
| 無快取 | 2 | 25.89 | 5 | 9,719 | 0 | 0 | ✅ | ❌ |
| 有快取 | 1（冷） | 25.48 | 5 | 10,220 | 0 | 0 | ✅ | — |
| 有快取 | 2（熱） | **0.00** | **0** | **0** | 5 | 3 | ✅ | ✅ |

- **速度與成本**：同一個問題第二次問時，從 25.5 秒變成 0.00 秒，LLM 呼叫與 token 都是 0。
- **表現**：
  - 無快取時，同樣的問題問兩次，答案不一樣（Gemini 即使溫度設 0 也不保證完全相同）。
  - 第 1 次還失敗了：模型的 Final Answer 直接照抄提示詞的格式說明「給使用者的完整回答」，沒有回報數值。
  - 有快取時，熱執行逐字重現第一次成功的答案。
  - 四次的輸出影像 SHA1 都相同，因為影像處理本身是確定性的。
- **代價**：
  - 快取只適合「同一個問題」。
  - 資料會變的函數（天氣、匯率）重用舊結果會過時。本作業把它們也快取，是為了讓 24 次比較用相同的資料；實際上線時應該設定有效期限（TTL）。
  - `calculate` 本來就只要幾毫秒，不需要快取。`manage_notes` 有寫檔的副作用，快取會讓「存筆記」被跳過，所以這兩個函數不快取。
- **快取實驗中的另一個小問題**：有快取的冷執行第 4 步，模型寫了「`Action: none`」並同時給了 Final Answer。當時的解析器把 `none` 當成函數名稱執行，多花了一步，所以冷 / 熱執行是 5 步而不是 4 步。解析器已修正（同時出現時直接接受 Final Answer），不影響結果的正確性。

### 2-5 進階：語音對話（TTS + STT）

- 第 10 個函數 `text_to_speech`：gTTS（zh-TW），失敗時改用 edge-tts。
- 第 11 個函數 `speech_to_text`：Whisper large-v3-turbo，輸出用 OpenCC 轉成繁體。
- 每一輪的流程：使用者語音 → `speech_to_text` → agent（11 個函數）→ 把 Final Answer 整理成適合朗讀的文字（去掉 Markdown、路徑只留檔名）→ `text_to_speech`。
- 對話歷史會帶進下一輪，所以第 3 輪的「剛剛那張照片」能對應到第 2 輪下載的檔案。
- 使用者的語音用 `text_to_speech` 合成，介面的「語音對話」分頁也可以用麥克風即時對話。

| 輪 | 使用者說的話 | 語音辨識結果 | CER | agent 使用的函數 | STT / agent / TTS 秒數 |
| ---: | :--- | :--- | ---: | :--- | :--- |
| 1 | 請幫我查一下台北明天的天氣。 | 請幫我查一下臺北明天的天氣 | 0% | get_weather × 2 | 5.0 / 67.5 / 0.4 |
| 2 | 那幫我從網路上找一張台北101的照片，分析一下拍得清不清楚。 | 那幫我從網路上找一張臺北101的照片分析一下拍得清不清楚 | 0% | fetch_photo → analyze_image | 0.2 / 17.4 / 0.2 |
| 3 | 把剛剛那張照片轉成黑白的，然後告訴我檔案存在哪裡。 | 把剛剛那張照片轉成黑白的然後告訴我檔案存在哪裡 | 0% | edit_image（grayscale） | 0.2 / 11.0 / 1.8 |

- **CER**：計算時忽略標點，並把「臺 / 台」視為同一字（OpenCC 會把台轉成臺）。
- **第 1 輪特別慢**：agent 先用辨識結果裡的「臺北」查天氣，地名服務找不到才改用 Taipei；之後 Gemini 又兩次回傳空白。
- **語音檔**：`Output/workspace/audio/user_turn*.mp3`（使用者）與 `reply_turn*.mp3`（agent 回覆）。完整過程截圖：`figures/runs/hw2_voice.png`。
- **第 2 輪朗讀被截斷（已修正的 bug）**：
  - 第 2 輪的 Final Answer 有 258 字，中間是沒有句號的條列。當時的 `speakable` 超過 220 字時只保留最後一個「。」之前的內容，結果只唸出第一句「我從 Wikimedia Commons 找到了一張臺北 101 的照片，並進行了影像分析。」（10 秒），沒有唸出「清晰」這個結論。
  - 文字版的回答是完整的，語音版漏了答案。
  - `speakable` 已改成以行或句子為單位累加，並且永遠不會回傳空字串。這次紀錄中的語音檔是修正前產生的。
- **語音辨識的錯誤例子**：三輪 CER 都是 0%，但使用者語音是 TTS 合成的，比真人說話清楚。函數示範（`figures/functions/11_speech_to_text.png`）用的 `Data/audio/question_zh.mp3` 同樣是 gTTS 合成的，Whisper 卻把「資料夾裡船的照片」辨識成「資料家裡傳的照片」。可見同音字在缺乏上下文時仍會出錯。

| `text_to_speech` | `speech_to_text` |
| :---: | :---: |
| ![tts](figures/functions/10_text_to_speech.png) | ![stt](figures/functions/11_speech_to_text.png) |

---

## 作業三：更全能的 AI Agent

### 3-1 兩個 Agent Skills

兩個 skill 都依 Agent Skills 的格式撰寫：`SKILL.md` 開頭的 YAML 寫名稱與描述，`scripts/` 放可執行腳本，`references/` 放參考文件。

| Skill | 用途 | 內容 |
| :--- | :--- | :--- |
| `panorama-studio` | 把重疊照片做成乾淨的全景圖，處理拼接失敗、黑邊與曝光 | SKILL.md（流程：檢查重疊 → 選模式 → 拼接 → 裁邊 → 曝光）；腳本：`check_overlap.py`、`stitch.py`、`crop_borders.py`、`auto_exposure.py`；參考：`troubleshooting.md`（錯誤碼與處理）、`projections.md`（圓柱、球面、小行星／兔子洞投影的公式，**沒有程式**） |
| `visual-report` | 把影像任務的成果整理成單一 HTML 成果報告，方便分享或繳交 | SKILL.md（參數與撰寫原則）；腳本：`make_report.py`（縮圖以 base64 內嵌、步驟表、結論）；參考：`style.md` |

**按需載入（投影片第 22–30 頁）**：
- **Level 1**：兩個 skill 的名稱與描述共 205 字元，一直放在系統提示中。
- **Level 2**：SKILL.md 本文（1,257 與 563 字元），agent 呼叫 `use_skill` 時才載入。
- **Level 3**：參考文件由 `read_skill_file` 讀進脈絡；腳本由 `run_skill_script` 執行，只有輸出進入脈絡，程式碼本身不佔 token。

### 3-2 以商用 AI Agent（Claude Code）測試

把兩個 skill 複製到 `HW09/.claude/skills/`（`Code.hw3.install_for_claude_code`），在 Claude Code 開啟 HW09 資料夾。Claude Code 會自動發現這兩個 skill，並依描述決定何時使用。

兩個測試任務（`Code/hw3.py` 的 `COMMERCIAL_TESTS`）交給一個新的 Claude Code 工作階段執行。任務敘述指定了要用哪個 skill，但沒有說要執行哪些腳本、讀哪些文件，要由 Claude Code 自己依 SKILL.md 決定。完整過程見 `figures/claude_code/session_log.md`，是從該工作階段的紀錄節錄的。

| 任務 | Claude Code 的動作（依序） | 結果 |
| :--- | :--- | :--- |
| 用 `panorama-studio` 檢查哪些照片能拼接，拼成全景並裁黑邊 | `Skill` 工具載入 SKILL.md → `check_overlap.py`（4 張）→ 發現 newspaper1 內點 0，**依 SKILL.md 指引讀 `troubleshooting.md`** → 排除報紙照片 → `stitch.py --mode panorama`（boat1–3）→ `crop_borders.py` → 看圖確認曝光一致，略過選用的 `auto_exposure.py` | `pano_cropped.jpg` 2531×986（保留 92.3%） |
| 用 `visual-report` 把 boat1–3 整理成 HTML 報告 | `Skill` 工具載入 SKILL.md → 讀 `references/style.md`，依其中的圖說格式撰寫 → 讀出照片尺寸 → `make_report.py`（3 張圖、3 個步驟、結論） | `report.html` 267 KB |

![Claude Code 用 visual-report 產生的報告](figures/claude_code/report_html.jpg)

**說明**
- **兩個 skill 在商用 agent 上可以直接使用**：Claude Code 依任務指定的 skill 呼叫 `Skill` 工具，系統載入 SKILL.md，它再照其中的流程執行腳本。它也只在需要時才讀參考文件：遇到 WEAK 才讀 `troubleshooting.md`，用不到投影就沒讀 `projections.md`。這驗證了 Level 2–3 的按需載入在別的 agent 上也成立。
- 上面兩個任務都指定了 skill 的名稱，所以另外做了下面的測試 2：不提 skill 名稱，看 Claude Code 會不會自己選用。
- **它發現的兩個 skill 問題**（作為之後的改進方向）：
  1. SKILL.md 把輸出路徑寫死在 `Output/workspace/`，遇到使用者指定其他位置時要自行調整。
  2. `crop_borders.py` 的停止條件允許 0.2% 的黑色像素，所以四角會殘留幾個像素寬的黑色三角。
- **與本作業 agent 的差異**：Claude Code 會用 `Read` 直接看圖判斷要不要做曝光調整；本作業的 agent 只能透過 `analyze_image` 的數值判斷。

**測試 2：任務不指定 skill**

給一個新的 Claude Code 工作階段的任務，完全沒有出現 skill 名稱：

> Data/stitch 資料夾裡的照片，有哪些可以合成一張寬的風景照？請幫我做出來（四周不要有黑邊），再做一份可以直接分享給同學看的成果頁面，放上原始照片和成品，說明你做了哪些步驟。

| 子任務 | Claude Code 的選擇 | 它回報的理由 |
| :--- | :--- | :--- |
| 哪些能拼、拼接、去黑邊 | 自行呼叫 `Skill` 工具載入 **panorama-studio** → `check_overlap.py`（排除報紙）→ `stitch.py` → `crop_borders.py` | 描述「把多張有重疊的照片拼接成全景圖並修整（檢查能否拼接…裁掉黑邊）」與任務正好對上 |
| 「四周不要有黑邊」 | 檢查後發現 skill 裁邊的結果四邊仍有暗像素（上 267、下 258、左 94、右 29），**自己寫了 `strict_crop.py`**（最大無黑像素矩形 + 3 px 安全邊界） | skill 的程式允許 0.2% 黑色像素，不符合要求；新結果 2509×944，四邊暗像素 0 |
| 可分享的成果頁 | 自行載入 **visual-report** → `make_report.py`（6 張圖、5 個步驟） | 描述「整理成一份可直接分享的 HTML 成果報告」符合需求 |
| 曝光 | 沒有使用 `auto_exposure.py` | 三張原圖平均亮度 107.5 / 98.5 / 104.3，很接近 |

這個測試在商用 agent 上驗證了兩件事：
- **只看 Level 1 的描述就能依子任務選對 skill。**
- **skill 的程式不夠用時，會讀完 skill、用完它的腳本後再自己寫程式補上**，和作業三要求的機制相同。

輸出在 `Output/claude_code_test/auto/`，過程見 `figures/claude_code/session_log.md` 的測試 2。

![Claude Code 自行選用 skill 產生的成果頁](figures/claude_code/auto_report_html.jpg)

### 3-3 影像任務：Skill + 自行撰寫程式碼

agent 同時擁有 11 個函數、2 個 skill（只看得到 Level 1）與 `write_and_run_python`。

> 任務：請把 Data/stitch/ 裡能拼接的照片做成全景圖並裁掉黑邊，接著把全景圖做成「小行星（little planet）」效果圖，最後把原始照片、全景圖與小行星圖整理成一份 HTML 成果報告。

| 步 | Decision | 動作 | 說明 |
| ---: | :--- | :--- | :--- |
| 1 | skill | `use_skill panorama-studio` | 任務與 skill 描述相符，載入 SKILL.md（Level 2） |
| 2 | code | `write_and_run_python`（列出 `Data/stitch/` 的檔案） | 沒有「列出資料夾」的函數或腳本，自己寫 3 行程式 |
| 3 | skill | `run_skill_script check_overlap.py`（4 張） | boat1–3 可拼接，newspaper1 與 boat3 的內點不足 |
| 4 | skill | `run_skill_script stitch.py`（boat1–3） | 全景 2539×1064 |
| 5 | skill | `run_skill_script crop_borders.py` | 2528×985，保留 92.3% |
| 6 | skill | `read_skill_file references/projections.md`（Level 3） | 找到小行星的公式，但 skill 沒有對應的腳本 |
| 7 | **code** | `write_and_run_python`（依公式用 `cv2.remap` 實作小行星） | 輸出 1600×1600 的 `little_planet.jpg` |
| 8 | skill | `use_skill visual-report` | 載入報告 skill |
| 9 | skill | `run_skill_script make_report.py`（6 張圖、4 個步驟、結論） | `stitch_report.html`（496 KB） |
| 10 | （格式錯誤） | 寫成 `Decision: answer` / `Action: none` | 系統回覆正確的結束格式 |
| 11 | answer | Final Answer | 列出每一步的方法、尺寸與檔案路徑 |

**「讀完 Skill 後發現沒有合適的程式碼，只能自己寫」的證據**
- 第 6 步讀到的 `projections.md` 只有座標轉換公式。
- 第 7 步的 Thought 寫著：「參考文件提供了「小行星（little planet）」效果的具體公式。**這不是現成的腳本**，所以我們用 `write_and_run_python` 寫一段程式碼來生成小行星圖」。
- 寫出的程式（`Output/workspace/code/agent_code_180516_03.py`）照文件實作了 `θ = atan2(dy, dx)`、`u = (θ+π)/(2π)·(W−1)`、`v = (1 − r/R)·(H−1)` 與 `cv2.remap`，一次就執行成功。

5 項自動檢查全部通過：載入了 skill、讀過 skill 後自行寫程式、自行寫的程式產生了影像、產生 HTML 報告、有 Final Answer。

其中「讀過 skill 後自行寫程式」的檢查比較寬鬆：只要求第一個 skill 動作在第一個 code 動作之前。所以它其實在第 2 步（列檔案）就成立了，真正的證據是上面第 6 步 → 第 7 步的過程。

| 裁黑邊後的全景 | 小行星效果（agent 自己寫的程式） |
| :---: | :---: |
| ![pano](Output/workspace/pano_cropped.jpg) | ![little planet](Output/workspace/little_planet.jpg) |

這組照片不是 360° 全景，所以小行星左側有一條接縫。`projections.md` 已提到這是預期現象。

agent 用 `visual-report` 產生的 HTML 報告（`Output/workspace/report/stitch_report.html`）截圖：`figures/runs/hw3_MAIN_report_html.jpg`。

### 3-4 進階：每一步的決策

**設計**
- 系統提示永遠同時列出 2 個 skill 的 Level 1 描述、11 個函數，以及 `write_and_run_python`。
- 格式規定每一步都要先寫 `Decision: skill | function | code | answer`。
- 系統記錄模型宣告的類型，也記錄實際執行的動作屬於哪一類，兩者可以互相核對。

**4 個任務**：四題的最佳動作各不相同，用來觀察選擇是否跟著任務變。

| 任務 | 題目 | 最佳的動作 | 步數 | skill | function | code | 宣告與實際一致 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| P1 | 台北明天會下雨嗎？最高溫幾度？ | 函數 | 3 | 0 | 2 | 0 | 2/2 |
| P2 | 拼全景出現 ERR_HOMOGRAPHY_EST_FAIL，怎麼處理？ | skill 的參考文件 | 3 | 2 | 0 | 0 | 3/3 |
| P3 | boat1.jpg 的天空大約占幾 %？ | 自己寫程式（沒有函數或腳本能算） | 2 | 0 | 0 | 1 | 1/1 |
| MAIN | 全景 → 小行星 → HTML 報告 | skill + 自己寫程式 | 11 | 7 | 0 | 2 | 9/9 |

一致率只計算有宣告 Decision 的步驟。
- Final Answer 的格式範本本來就沒有 Decision 這一行，所以 P1、P3、MAIN 各有一個回答步驟沒有宣告；這 3 步與格式錯誤的步驟都不計入。
- `HW09_notebook_executed.ipynb` 的 3-4 輸出是用舊的計算方式：把這 3 個沒宣告的回答步驟算成「不一致」，所以顯示 MAIN 9/10、P1 2/3、P2 3/3、P3 1/2，合計 15/18。
- 計算方式是在執行後才改的（`Code/hw3.py` 的 `decision_table`），兩種數字都來自同一份紀錄。實際有宣告的 15 步中，沒有任何一步宣告與動作不符。

- **P1**：只用 `get_weather`。第一次用中文「台北」查不到，第二次改用 Taipei，沒有去載入任何 skill。
  - 但答案是錯的：它把今天（11/30，最高 25.3°C）當成明天回答，正確是 12/01、最高 26.5°C。
  - 作業三的提示詞沒有作業一 TRIPO 那條「days=2 時第 2 筆是明天」的技巧，所以出現和 1-4 中 Qwen 一樣的錯誤。這一題證明的是「選了函數」這個決策，而不是答案正確。
- **P2**：先 `use_skill panorama-studio`，再依 SKILL.md 的指引讀 `references/troubleshooting.md`，照文件回答原因（重疊區缺乏紋理、模式選錯）與處理方式（改用 scans 等）。
- **P3**：11 個函數裡沒有能算天空比例的，兩個 skill 也不相關，所以直接選 code。程式用 HSV 遮罩計算，得到 17.5%。
- **MAIN**：有現成腳本的步驟（檢查重疊、拼接、裁邊、報告）都選 skill，沒有的（列檔案、小行星）才選 code。
  - 值得注意的是功能重疊時的選擇：拼接、裁邊、檢查重疊也有對應的函數（`stitch_images`、`edit_image` 的 `crop_borders`、`analyze_image` 的 `compare_with`），但 agent 全部改用 skill 腳本。
  - 第 1 步的 Thought 是「這需要用到 panorama-studio 與 visual-report 兩個 Skill。首先載入 panorama-studio」。它在一開始就依任務敘述與 skill 描述的相符程度決定走 skill，載入後就沿用 skill 的流程。
  - 兩條路都能完成，所以這說明的是「選擇」，不代表 skill 比函數好。

綜合來看，agent 的每一步都是從 skill、function、code 三類中選一類，而且選擇會隨任務改變，不是固定流程。逐步的 Thought 與決策見 Notebook 3-4 的決策表，或 `figures/runs/hw3_*.png`。

### 3-5 期末報告想法

已於截止時間（2026/12/1 14:00）前填寫課程的期末報告想法表單。

---

## 介面

`Code/ui.py`（Gradio）有四個分頁：
- **函數測試**：選擇 11 個函數之一，填 JSON 參數後呼叫，顯示回傳內容與影像 / 語音（`figures/functions/` 的截圖）。
- **AI Agent**：可選動作空間（作業一 5 個 / 作業二 8 或 9 個 / 作業三 11 個 + 2 個 skill + 自行寫程式）、LLM 與 Prompting；顯示 Final Answer、完整 ReAct 過程與產生的影像。
- **語音對話**：麥克風或上傳語音 → 辨識 → agent → 語音回覆，保留對話歷史。
- **執行紀錄**：瀏覽 Notebook 存下的每一次執行，不需要 API 金鑰（`figures/runs/` 的截圖）。

---

## 執行環境與時間

| 項目 | 內容 |
| :--- | :--- |
| 硬體 | 實驗室伺服器 RTX 2080 Ti 11 GB；Colab 連不上 runtime，改在伺服器執行 |
| 執行方式 | `jupyter nbconvert --execute`；每個實驗的結果都存檔，中斷後重跑會接續 |
| Gemini | 免費額度，每分鐘 10 次（程式控制呼叫間隔） |
| 第一次執行 | 39/161 個步驟遇到 Gemini 空白回覆，且當時沒有記錄原因 |
| 第二次執行 | 加入重試與 `finish_reason` 紀錄後，重跑受影響的部分：Gemini few-shot / TRIPO、拼接、語音、作業三。其他沒有空白回覆的執行，新舊程式行為完全相同，直接沿用 |

---

## 限制與說明

1. 每種設定只跑一次（Gemini 溫度 0、Qwen greedy），每種測試 4 題，1 題的差異就是 25 個百分點。
2. Gemini 的 `MALFORMED_RESPONSE` 是 API 端的行為，我們只能記錄與重試，無法確定原因。few-shot 與 TRIPO 的成績受它影響。
3. `write_and_run_python` 以獨立程序、時間上限 180 秒、固定工作目錄執行，但**不是安全沙箱**。只適合在自己的 Colab / 伺服器上執行自己設計的任務。
4. 天氣與匯率會隨時間變化。為了公平比較，作業一的 24 次執行使用快取中的同一份資料，見 2-4 的說明。
5. 語音對話中「使用者的聲音」由 TTS 合成，辨識率比真人錄音樂觀。介面支援麥克風即時對話。
6. 拼接測試照片來自 OpenCV 官方測試資料（`opencv_extra`，Apache-2.0）；網路照片來自 Wikimedia Commons，保留作者與授權。
7. **執行後才修正的程式問題**。以下都在程式中改好了，但本報告的紀錄是修正前產生的，所以照實列出：
   - **筆記檔位置**：作業一的實驗會改掉筆記檔的位置，導致作業二的拼接任務把一則筆記存進了 `Output/hw1_runs/notes_gemini__tripo__T2B.json`。作業一的檢查在那之前已經完成，不影響結果；現在作業二、三各自使用 `Output/workspace/notes.json`。
   - **解析器**：`Action: none` 和 Final Answer 同時出現時，舊版會把 `none` 當成函數名稱執行（見 2-4）。
   - **朗讀截斷**：語音朗讀在條列式回答時被截斷（見 2-5）。
   - **計算機的逗號**：`calculate` 原本會刪掉所有逗號，使 `round(x, 2)` 這類有多個參數的運算式出錯。報告中的運算式都沒有逗號，不受影響；現在只刪除數字之間的千分位逗號。
8. **`get_weather` 的參數說明會誤導模型**：說明寫「中文或英文皆可」，但部分中文地名查不到（見 1-4 第 3 點）。為了和這次執行的提示詞一致，說明文字沒有修改。
