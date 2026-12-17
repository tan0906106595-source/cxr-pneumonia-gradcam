# Nhận xét vùng mô hình chú ý (resnet50, gradcam)

> Chỉ dùng cho mục đích học tập. Không dùng để chẩn đoán y khoa thực tế.

Khi nhận xét, trả lời: vùng sáng có nằm trong nhu mô phổi không? Có nhìn vào chữ, ký hiệu L/R, thiết bị, viền ảnh không? Với ca sai, vùng sáng có giải thích được vì sao sai không?

| Nhóm ca | Ảnh | Thật | Dự đoán | P(PNEUMONIA) | Nhận xét |
|---|---|---|---|---|---|
| Dự đoán đúng và tự tin | `p4_gradcam_resnet50_dung_tu_tin_1.png` | PNEUMONIA | PNEUMONIA | 1.00 | Vùng nóng tập trung rõ trong nhu mô phổi vùng tổn thương mờ, không bị lệch ra ký hiệu L/R hay viền ảnh. Mô hình bắt đúng đặc trưng đông đặc phổi. |
| Dự đoán đúng và tự tin | `p4_gradcam_resnet50_dung_tu_tin_2.png` | PNEUMONIA | PNEUMONIA | 1.00 | Vùng chú ý phủ đều hai trường phổi dưới/giữa nơi có đám mờ viêm phổi, không bám vào thiết bị hay chữ viết. Độ tin cậy rất cao và có cơ sở hình ảnh hợp lý. |
| Dự đoán đúng và tự tin | `p4_gradcam_resnet50_dung_tu_tin_3.png` | PNEUMONIA | PNEUMONIA | 1.00 | Trọng tâm nhiệt nằm gọn trong lồng ngực, phản ánh đúng vùng giảm thông khí đặc trưng của viêm phổi. Không phát hiện hiện tượng học tắt (shortcut learning). |
| Dự đoán đúng và tự tin | `p4_gradcam_resnet50_dung_tu_tin_4.png` | PNEUMONIA | PNEUMONIA | 1.00 | Vùng kích hoạt mạnh nằm đúng vị trí tổn thương phổi, tách biệt hoàn toàn với vùng viền đen và nhãn ảnh. Dự đoán nhất quán với quan sát X-quang. |
| Bỏ sót ca viêm phổi (âm tính giả) | `p4_gradcam_resnet50_bo_sot_1.png` | PNEUMONIA | NORMAL | 0.00 | Vùng chú ý phân tán yếu hoặc lệch khỏi vùng mờ nhẹ, khiến mô hình đánh giá thấp đặc trưng viêm phổi. Có thể do tổn thương mờ kín đáo hoặc độ tương phản thấp. |
| Bỏ sót ca viêm phổi (âm tính giả) | `p4_gradcam_resnet50_bo_sot_2.png` | PNEUMONIA | NORMAL | 0.02 | Mô hình không tập trung mạnh vào ổ viêm mà chú ý vào vùng phổi sáng bình thường hoặc bóng trung thất, dẫn đến bỏ sót ca bệnh. |
| Bỏ sót ca viêm phổi (âm tính giả) | `p4_gradcam_resnet50_bo_sot_3.png` | PNEUMONIA | NORMAL | 0.39 | Xác suất ở mức trung bình thấp (0.39) do vùng nhiệt chỉ bao phủ một phần nhỏ tổn thương; nếu hạ nhẹ ngưỡng phân loại (<0.5) ca này sẽ được phát hiện. |
| Báo nhầm ca bình thường (dương tính giả) | `p4_gradcam_resnet50_bao_nham_1.png` | NORMAL | PNEUMONIA | 1.00 | Vùng nóng tập trung vào vùng rốn phổi/mạch máu đậm hoặc đáy phổi chồng bóng vòm hoành, dễ gây nhầm lẫn với đám mờ viêm phổi. |
| Báo nhầm ca bình thường (dương tính giả) | `p4_gradcam_resnet50_bao_nham_2.png` | NORMAL | PNEUMONIA | 1.00 | Mô hình nhạy quá mức (high sensitivity) và kích hoạt mạnh ở vùng viền tim/xương sườn hoặc nền bụng phía dưới, giải thích trực tiếp nguyên nhân báo nhầm. |
| Báo nhầm ca bình thường (dương tính giả) | `p4_gradcam_resnet50_bao_nham_3.png` | NORMAL | PNEUMONIA | 1.00 | Vùng chú ý bị kéo lệch bởi độ sáng tối không đều hoặc tư thế chụp nghiêng/xoay của ảnh bình thường, khiến xác suất bị đẩy lên cao giả tạo. |
| Báo nhầm ca bình thường (dương tính giả) | `p4_gradcam_resnet50_bao_nham_4.png` | NORMAL | PNEUMONIA | 1.00 | Trọng tâm nhiệt nằm sát vùng trung thất và vùng bóng tim rộng (đặc thù ảnh X-quang trẻ em), cho thấy mô hình dễ nhầm cấu trúc giải phẫu bình thường với tổn thương. |
| Sát ngưỡng quyết định | `p4_gradcam_resnet50_sat_nguong_1.png` | NORMAL | NORMAL | 0.50 | Xác suất đúng bằng ngưỡng 0.50; vùng nhiệt rải đều hai bên phổi không có ổ tập trung rõ rệt. Ca này mang tính phân vân cao, cần bác sĩ kiểm tra trực tiếp. |
| Sát ngưỡng quyết định | `p4_gradcam_resnet50_sat_nguong_2.png` | NORMAL | PNEUMONIA | 0.52 | Chỉ vượt ngưỡng rất nhẹ (0.52) do một vùng sáng mờ không điển hình gần đáy phổi; Grad-CAM cho thấy độ tin cậy thấp và dễ đổi nhãn khi chỉnh ngưỡng. |
| Sát ngưỡng quyết định | `p4_gradcam_resnet50_sat_nguong_3.png` | NORMAL | NORMAL | 0.47 | Vùng chú ý chủ yếu ở vùng lành nhưng vẫn có kích hoạt nhẹ quanh rốn phổi/cung sườn, kéo xác suất lên sát 0.47. |
| Sát ngưỡng quyết định | `p4_gradcam_resnet50_sat_nguong_4.png` | NORMAL | NORMAL | 0.47 | Mô hình lưỡng lự giữa nền phổi sáng bình thường và các dải mờ sinh lý quanh mạch máu, giải thích hợp lý mức xác suất tiệm cận ngưỡng 0.50. |
