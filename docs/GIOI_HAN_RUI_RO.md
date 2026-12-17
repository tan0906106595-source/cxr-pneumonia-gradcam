# Đóng góp Phần 3 cho tài liệu `docs/GIOI_HAN_RUI_RO.md`

## Giới hạn và rủi ro dưới góc nhìn đánh giá mô hình & chỉ số lâm sàng

Liên hệ trực tiếp với nội dung **Thách thức và trách nhiệm của Trí tuệ nhân tạo** trong học phần *IT6094 (Bài 1)* — đặc biệt là các vấn đề về **Thiên lệch dữ liệu**, **Căn chỉnh mục tiêu (độ đo sai lệch)** và **Trách nhiệm pháp lý trong y tế** — quá trình đánh giá mô hình cho thấy 5 giới hạn quan trọng cần lưu ý trước khi cân nhắc triển khai thực tế:

1. **Bất đối xứng rủi ro giữa False Negative (FN) và False Positive (FP):**
   - Trong chẩn đoán viêm phổi, một ca **bỏ sót bệnh (FN)** có thể khiến bệnh nhân (đặc biệt là trẻ nhỏ hoặc người cao tuổi) không được điều trị kịp thời và dẫn đến biến chứng nguy hiểm. Ngược lại, **báo động giả (FP)** quá nhiều lại gây quá tải cho bác sĩ đọc phim, tốn kém chi phí xét nghiệm bổ sung và gây lo lắng cho bệnh nhân.
   - Chỉ tối ưu **Accuracy** là không đủ (thậm chí nguy hiểm) vì dữ liệu bị mất cân bằng (~74% PNEUMONIA ở tập huấn luyện). Cần luôn báo cáo song song **Sensitivity**, **Specificity**, **ROC-AUC** và điều chỉnh **ngưỡng quyết định (threshold)** theo đúng bối cảnh sàng lọc.

2. **Thiên lệch quần thể dữ liệu (Dataset & Population Bias):**
   - Bộ dữ liệu Kaggle *Chest X-Ray Images (Pneumonia)* (Kermany et al.) được thu thập chủ yếu từ bệnh nhi **1–5 tuổi** tại một cơ sở y tế duy nhất (Trung tâm Y tế Phụ nữ và Trẻ em Quảng Châu).
   - Khi áp dụng sang phim X-quang người lớn, người cao tuổi hoặc chụp từ máy X-quang / giao thức khác (*domain shift*), hiệu năng thực tế (đặc biệt là Specificity và độ hiệu chuẩn xác suất) có thể suy giảm đáng kể so với kết quả trên tập Test nội bộ.

3. **Giới hạn của bài toán phân loại nhị phân (NORMAL vs. PNEUMONIA):**
   - Hệ thống hiện tại chỉ phân biệt nhị phân giữa phổi bình thường và viêm phổi, chưa tách biệt sâu viêm phổi do vi khuẩn vs. virus hay phân biệt với các bệnh lý phổi khác có hình ảnh mờ tương tự (lao phổi, tràn dịch màng phổi, phù phổi, ung thư phổi).

4. **Độ tin cậy của xác suất đầu ra (Probability Calibration):**
   - Giá trị `y_prob` từ hàm Softmax của mạng CNN sâu thường có xu hướng *quá tự tin (overconfident)* ngay cả ở các ca dự đoán sai. Do đó, con số phần trăm hiển thị trên giao diện chỉ mang tính tham khảo tương đối, không nên diễn giải tuyệt đối như xác suất mắc bệnh thực sự nếu chưa qua bước hiệu chuẩn (*Temperature Scaling / Platt Scaling*) trên tập dữ liệu đa trung tâm.

5. **Vai trò hỗ trợ — không thay thế bác sĩ:**
   - Kết quả từ mô hình (kể cả khi đạt ROC-AUC cao và có bản đồ nhiệt Grad-CAM) chỉ đóng vai trò **công cụ hỗ trợ sàng lọc và ưu tiên ca bệnh (decision support / triage)**. Quyết định chẩn đoán và phác đồ điều trị cuối cùng bắt buộc phải do bác sĩ chuyên khoa thực hiện, kết hợp lâm sàng, xét nghiệm và tiền sử bệnh nhân.
