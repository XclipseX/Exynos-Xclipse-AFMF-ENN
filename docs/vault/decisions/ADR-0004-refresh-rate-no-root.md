---
type: decision
tags: [refresh-rate, 120hz, research]
updated: 2026-12-05
---
# ADR-0004: 120 Hz không root — bỏ phiếu 1 lần, không ép lại theo chu kỳ
Nguồn: [[gemini-2026-12-05-120hz.pdf]] (Gemini Deep Research, có trích AOSP; một số mục ghi SUY ĐOÁN/chưa rõ Samsung).
- Overlay không focus không thể thắng game đặt preferredDisplayModeId 60 Hz (ExplicitExact, Vote ưu tiên 6) hay trần GOS/DisplayModeDirector. Ghi min/peak_refresh_rate cần quyền ngoài WRITE_SETTINGS và dù ghi được chỉ ưu tiên 3.
- Khả thi có điều kiện: người dùng bật Game Booster → "Gaming motion smoothness" = 120 Hz (và Developer options "Disable default frame rate for games" nếu có), game chỉ giới hạn render 60 fps (không khoá mode 60 Hz). Khi đó phiếu FIXED_SOURCE 120 của overlay kéo màn hình lên 120 Hz.
- Gọi setFrameRate/ghi Settings mỗi 250 ms không tăng trọng số, gây tính lại chế độ + nguy cơ nháy LTPO → đã bỏ (ProjectionService.hzWatch chỉ còn theo dõi).
- Overlay đổi sang OPAQUE để SurfaceFlinger cull lớp game (giảm ~1 lớp đọc DPU).
- Việc tiếp theo (chưa làm, cần đo trên máy): Single-App capture; swapchain ít ảnh hơn + present_wait/display_timing (cần đổi chỗ acquire sang NnPost vì NnPre đang giữ 2 ảnh/slot); NPU IO int8 + zero-copy DMA-BUF qua LiteRT C++ (Kotlin TensorBuffer không có); shader fp16. ADPF có thể không được One UI 8 hỗ trợ → chỉ dùng phòng thủ.
