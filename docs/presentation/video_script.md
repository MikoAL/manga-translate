# Demo 影片腳本（3 分鐘內）

錄製建議：螢幕錄影＋旁白，1080p。事先跑好 `out/demo_project`，並開好工作台：

```bash
uv run manga-translate serve --project out/demo_project --port 8000
```

| 時間 | 畫面 | 旁白重點 |
|---|---|---|
| 0:00–0:20 | 簡報封面 → 第 2 頁 | 我做的是日文漫畫翻成繁中的系統。想回答的問題：哪些步驟可以交給 AI，哪些還需要人。 |
| 0:20–0:45 | 簡報第 5 頁流程圖 | 三階段：偵測分類 → 清字（LaMa 生成式修補）＋翻譯（多模態 LLM）→ 直書嵌字。全部在筆電 CPU 上跑，只有翻譯呼叫 DeepSeek API。 |
| 0:45–1:00 | 終端機執行 `uv run manga-translate run data/open-mantra/images/rasetugari/ja/039.jpg -o out/video_demo`（可剪接加速） | 一行指令跑完整頁，每個中間結果都會存檔。 |
| 1:00–1:50 | 工作台：切到第 39 頁，依序點 Original → Kinds → Marks → Cleaned → Final | Kinds：每個框依背景分類；Marks：送給 LLM 的標號圖；Cleaned：純色框直接填色，網點和無框文字用 LaMa 補背景；Final：直書嵌字成果。 |
| 1:50–2:20 | 點 #10 無框文字；拖一個頂點；改一個字的譯文 → Save & Re-typeset；示範 + Draw Region | AI 做錯的地方，人可以直接修，只重跑需要的階段。人工修改次數會被記錄下來。 |
| 2:20–2:45 | 簡報第 9 頁（LaMa bug）、第 12 頁（消融實驗） | 最大的問題是 LaMa 補出黑斑，原因是遮罩縮放方式不一致，修正後 PSNR 從 2.7 dB 升到 47 dB。給 LLM 看圖片後，它標記的 OCR 錯誤區錯誤率是其他區域的 4.2 倍。 |
| 2:45–3:00 | 簡報第 20 頁 | 結論：偵測、清字、嵌字可以高度自動化，翻譯仍需要人校對，所以定位是「全自動為主、人工微調」。 |

錄完上傳 YouTube（可設「不公開」），再把連結放進 PDF：

```bash
uv run --no-project --with segno python docs/presentation/build.py \
    --youtube https://youtu.be/你的影片 --repo https://github.com/你的帳號/manga-translate
```
