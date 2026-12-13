# DCT + Arnold 浮水印與影像處理工作室 (DCT + Arnold Watermarking Studio)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tony950316/dct-arnold-watermark-studio/blob/main/Untitled23.ipynb)

本系統為基於 Python、OpenCV 與 Gradio 開發之互動式影像處理與頻域數位浮水印工作室，支援即時參數調整、動態流程圖視覺化與客觀畫質評估。

## 🚀 如何直接開啟網頁 App（免安裝環境）
1. 點擊上方藍色的 **Open in Colab** 按鈕。
2. 進入 Google Colab 頁面後，點擊上方選單的 **「執行階段 (Runtime)」→「全部執行 (Run all)」**。
3. 等待約 20 秒環境自動載入完成，點擊輸出區塊最下方的 **`https://xxxx.gradio.live`** 公開連結，即可進入完整的互動式網頁操作介面！

## ✨ 主要功能模組
- **影像載入與色空間轉換**：支援 RGB / YUV 通道動態調整與直方圖即時顯示。
- **空間域濾波器**：支援自訂 $3\times 3$ 與 $5\times 5$ 卷積核（Convolution Kernel）與正規化處理。
- **DCT + 廣義 Arnold 置亂浮水印**：支援頻域浮水印嵌入、金鑰置亂與盲提取還原。
- **客觀與主觀品質評估**：即時計算 PSNR 與 SSIM 指標，並自動生成含參數數值的中文處理流程圖。
