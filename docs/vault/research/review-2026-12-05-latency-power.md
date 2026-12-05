---
type: architecture
tags: [review, latency, power, bandwidth]
updated: 2026-12-05
---
# Review 2026-12-05: trễ / điện / băng thông (frame gen)

Ưu tiên (ước lượng lợi ích, chưa đo):
1. Overlay đang TRANSLUCENT (`VideoOverlay.kt` LayoutParams PixelFormat.TRANSLUCENT, surface RGBA_8888) → SurfaceFlinger phải blend và vẫn đọc layer game full-screen mỗi vsync. Đổi sang OPAQUE + swapchain compositeAlpha OPAQUE để SF/HWC cắt layer game bị che → giảm băng thông DPU.
2. Swapchain 5 ảnh FIFO (`pipeline.cpp:784`) → hàng đợi present có thể dồn tới ~4 vsync trễ. Giảm 3 ảnh + giới hạn khung chờ present (VK_GOOGLE_display_timing / present_wait) để trễ ổn định.
3. NPU IO float32: nnIn 6×proc×4 B (640x288 ≈ 4.4 MB) + flow 5×flow×4 B (≈ 0.9 MB), mỗi khung chép CPU 2 lần (GPU buffer → FloatArray → TensorBuffer, `LiteRtBackend.kt:134-145`). Lượng tử int8 ngay trong `preprocess.comp` (giảm 4×) và tiến tới zero-copy (TensorBuffer trên AHB/dma-buf) → bớt ~0.5 GB/s DRAM ở 60 fps.
4. Shader dùng float32 toàn bộ; RDNA chạy fp16 packed 2×: `float16_t`/mediump cho warp/preprocess/blockmatch → ít ALU/điện hơn ở cùng xung.
5. `presentReal` chờ fence trong `mu_` (`pipeline.cpp:~1811`) → chặn NnPost/luồng khác; tách chờ ra ngoài khoá.
6. Capture full-res qua MediaProjection buộc SF tổng hợp thêm 1 lần mỗi khung (RenderEngine). Tuỳ chọn chụp 0.75× (người dùng chọn) giảm cả chi phí SF lẫn warp.
7. Không dựa governor: khối lượng việc cố định mỗi khung (không tự đổi tier), báo ADPF PerformanceHint (CPU) với target = chu kỳ nguồn; GPU/NPU: chọn mức xử lý thấp nhất đạt chất lượng.
8. Ép 120 Hz không root: xem prompt nghiên cứu [[gemini-prompt-2026-12-05]].
