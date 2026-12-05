---
type: snippet
tags: [research, prompt, refresh-rate, latency]
updated: 2026-12-05
---
# Prompt Gemini Deep Research (2026-12-05)

```
Bạn là chuyên gia Android graphics/display (SurfaceFlinger, HWC, DisplayManager), Vulkan trên Android và Samsung One UI. Hãy nghiên cứu sâu, CHỈ dựa trên nguồn kiểm chứng được (AOSP source/commit/CTS, tài liệu developer.android.com, Samsung developer, bài kỹ thuật, issue tracker, mã nguồn app thật trên GitHub, báo cáo đo đạc). Mỗi khẳng định phải kèm link nguồn. Phân biệt rõ: [ĐÃ KIỂM CHỨNG trên Android 16/One UI 8] / [CÓ TRONG AOSP nhưng chưa rõ Samsung] / [SUY ĐOÁN]. Không bịa API.

BỐI CẢNH
- App Android tự viết (không root, không ADB, không Shizuku, không Device Owner, không chữ ký hệ thống), máy Galaxy S26+ SM-S947B, Exynos 2600 (GPU Xclipse 960, NPU), Android 16, One UI 8.x, màn LTPO hỗ trợ tới 120 Hz.
- App làm frame generation kiểu AFMF: MediaProjection chụp màn hình game → GPU (Vulkan compute) + NPU (LiteRT 2.3 + Samsung dispatch) nội suy khung → hiển thị qua một cửa sổ overlay toàn màn hình (TYPE_ACCESSIBILITY_OVERLAY từ AccessibilityService của app, chứa SurfaceView; Vulkan swapchain FIFO).
- Mục tiêu: game chạy 60 fps → hiển thị 120 fps. Vấn đề: khi game ở foreground, hệ thống (game tự gọi Surface.setFrameRate/preferredDisplayModeId, Game Mode/GameManager, Samsung Game Booster/GOS, hoặc chính sách nhiệt/pin) giữ màn hình ở 60 Hz, nên khung nội suy không hiển thị được.
- Đã thử: (a) Surface.setFrameRate(120, FRAME_RATE_COMPATIBILITY_FIXED_SOURCE, CHANGE_FRAME_RATE_ALWAYS) trên surface overlay; (b) WindowManager.LayoutParams.preferredDisplayModeId/preferredRefreshRate trên cửa sổ overlay; (c) ghi Settings min_refresh_rate/peak_refresh_rate (System/Secure/Global) — cần WRITE_SETTINGS/WRITE_SECURE_SETTINGS, bị chặn hoặc không có tác dụng khi game giữ 60 Hz; liên tục ghi lại mỗi 250 ms cũng không đủ.

CÂU HỎI 1 (ưu tiên cao nhất): Ép/giữ tần số quét 120 Hz khi game đang chạy, KHÔNG root/ADB/Shizuku
1. Thuật toán chọn refresh rate của SurfaceFlinger (RefreshRateSelector/Scheduler, layer votes, LayerHistory, frame rate category, "Game default frame rate", GameManager.setGameModeConfig/Game frame rate override, DisplayManager "app requested refresh rate range", "touch boost", "idle timer") trên Android 15/16: vote của một cửa sổ overlay KHÔNG focus (accessibility overlay / TYPE_APPLICATION_OVERLAY) được tính thế nào so với app foreground? Có trường hợp nào vote của overlay thắng (ví dụ FIXED_SOURCE + layer có nội dung cập nhật liên tục, setFrameRateCategory HIGH, setFrameRate trên SurfaceControl qua SurfaceControl.Transaction, ASurfaceTransaction_setFrameRateWithChangeStrategy, frameRateSelectionPriority)? Dẫn mã AOSP cụ thể (file/hàm).
2. Các API công khai/được phép cho app thường hoặc AccessibilityService có thể ảnh hưởng mode màn hình hệ thống: AccessibilityService (có quyền gì liên quan display?), DisplayManager.setUserPreferredDisplayMode/RefreshRate (quyền gì?), ContentResolver Settings nào app thường ghi được (WRITE_SETTINGS "Modify system settings") có tác dụng tới refresh rate trên Samsung (vd. key riêng Samsung như "refresh_rate_mode", "peak_refresh_rate", "min_refresh_rate", "user_refresh_rate"...) — kiểm chứng key nào thực sự tồn tại và có hiệu lực trên One UI 7/8.
3. Samsung: Game Booster / Game Launcher / GOS có tuỳ chọn per-game refresh rate ("Game performance", "Frame rate", "Refresh rate" theo game, Game Plugins / Game Booster+ / Good Lock module) mà NGƯỜI DÙNG có thể bật thủ công để game được chạy 120 Hz? Liệt kê đúng tên menu trên One UI 8, giới hạn, và game nào bị khoá cứng (Genshin Impact, Liên Quân Mobile/Arena of Valor).
4. Cách các app thực tế đã làm được (Lossless Scaling Android?, "frame generation" overlay apps, Refresh rate overlay apps, "Galaxy Max Hz", "SetEdit" style, Tasker...): cơ chế thật là gì, có cần ADB/root không, còn hoạt động trên Android 16 không.
5. Nếu không thể ép hệ thống: cách để overlay của app tự hiển thị 120 khung/giây khi mode đang 60 Hz có tồn tại không (ví dụ chế độ VRR/LTPO, frame rate override per-uid, SurfaceView với setFrameRate được "app override")? Kết luận rõ: KHẢ THI / KHÔNG KHẢ THI / KHẢ THI CÓ ĐIỀU KIỆN, kèm điều kiện.
6. Chiến lược "liên tục ép lại" khi game hạ xuống 60 Hz: có API callback (DisplayManager.DisplayListener, Choreographer, SurfaceControl.addOnJankDataListener...) để phát hiện nhanh và vote lại không? Độ trễ phản ứng, chi phí pin, rủi ro nhấp nháy.

CÂU HỎI 2: Giảm độ trễ và băng thông khi hiển thị qua overlay
1. Cửa sổ overlay full-screen để OPAQUE (PixelFormat.OPAQUE / RGBX) + VkSwapchain compositeAlpha OPAQUE: SurfaceFlinger/HWC Exynos có loại bỏ (cull) layer game bị che hoàn toàn không, tiết kiệm bao nhiêu băng thông/điện DPU? Điều kiện để HWC dùng device composition thay vì GPU composition.
2. Vulkan trên Android 16: số ảnh swapchain tối ưu cho trễ thấp (FIFO 3 ảnh?), VK_GOOGLE_display_timing, VK_KHR_present_wait/present_id có trên driver Xclipse không, cách đo trễ present thực tế; có MAILBOX/FIFO_RELAXED không.
3. MediaProjection/VirtualDisplay: chi phí thật (SurfaceFlinger RenderEngine phải tổng hợp thêm cho VirtualDisplay mỗi khung?), độ trễ từ khi game present tới khi ImageReader nhận khung; cách giảm (độ phân giải VirtualDisplay thấp hơn, cờ VIRTUAL_DISPLAY_FLAG_*, usage AHardwareBuffer, maxImages).

CÂU HỎI 3: Zero-copy NPU và tiết kiệm điện không phụ thuộc governor
1. LiteRT 2.x (CompiledModel, Kotlin/C++ API) với Samsung dispatch (libLiteRtDispatch_Samsung.so, ENN): tạo TensorBuffer từ AHardwareBuffer hoặc dma-buf fd (LiteRtCreateTensorBufferFromAhwb / FromDmaBuf / TensorBuffer.createFromAhwb...) để GPU (Vulkan) ghi thẳng tensor vào bộ nhớ NPU đọc, không chép qua CPU. Hàm/phiên bản cụ thể, ví dụ mã, giới hạn (layout, alignment, int8).
2. Vulkan compute trên Xclipse (RDNA): lợi ích đo được của fp16 (shaderFloat16, packed math), subgroup ops, đọc/ghi ảnh RGBA8 vs buffer; cách giảm băng thông bộ nhớ trong warp full-HD.
3. Android ADPF (PerformanceHintManager, reportActualWorkDuration với GPU duration trên Android 16, setPreferPowerEfficiency), Game Mode/GameManager cho app không phải game: dùng để giữ hiệu năng ổn định, mát, ít điện mà không cần root; thực tế Samsung có tôn trọng không.

ĐẦU RA YÊU CẦU
- Mỗi câu hỏi: kết luận ngắn (1–3 dòng) → chi tiết kỹ thuật → mã mẫu Kotlin/C++ khi có → nguồn.
- Một bảng tổng hợp cuối: phương án | cần quyền gì | có chạy trên Android 16 + One UI 8 không | mức chắc chắn | nguồn.
- Danh sách "không làm được nếu không có root/ADB/Shizuku" ghi rõ lý do kỹ thuật (quyền signature/privileged nào chặn).
```
