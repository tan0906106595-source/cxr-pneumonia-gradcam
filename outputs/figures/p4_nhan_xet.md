# Nhận xét vùng mô hình chú ý (resnet50, gradcam)

> Chỉ dùng cho mục đích học tập. Không dùng để chẩn đoán y khoa thực tế.

Khi nhận xét, trả lời: vùng sáng có nằm trong nhu mô phổi không? Có nhìn vào chữ, ký hiệu L/R, thiết bị, viền ảnh không? Với ca sai, vùng sáng có giải thích được vì sao sai không?

| Nhóm ca | Ảnh | Thật | Dự đoán | P(PNEUMONIA) | Nhận xét |
|---|---|---|---|---|---|
| Dự đoán đúng và tự tin | ![](p4_gradcam_resnet50_dung_tu_tin_1.png) | PNEUMONIA | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Dự đoán đúng và tự tin | ![](p4_gradcam_resnet50_dung_tu_tin_2.png) | PNEUMONIA | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Dự đoán đúng và tự tin | ![](p4_gradcam_resnet50_dung_tu_tin_3.png) | PNEUMONIA | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Dự đoán đúng và tự tin | ![](p4_gradcam_resnet50_dung_tu_tin_4.png) | PNEUMONIA | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Bỏ sót ca viêm phổi (âm tính giả) | ![](p4_gradcam_resnet50_bo_sot_1.png) | PNEUMONIA | NORMAL | 0.00 | _điền nhận xét_ |
| Bỏ sót ca viêm phổi (âm tính giả) | ![](p4_gradcam_resnet50_bo_sot_2.png) | PNEUMONIA | NORMAL | 0.02 | _điền nhận xét_ |
| Bỏ sót ca viêm phổi (âm tính giả) | ![](p4_gradcam_resnet50_bo_sot_3.png) | PNEUMONIA | NORMAL | 0.39 | _điền nhận xét_ |
| Báo nhầm ca bình thường (dương tính giả) | ![](p4_gradcam_resnet50_bao_nham_1.png) | NORMAL | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Báo nhầm ca bình thường (dương tính giả) | ![](p4_gradcam_resnet50_bao_nham_2.png) | NORMAL | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Báo nhầm ca bình thường (dương tính giả) | ![](p4_gradcam_resnet50_bao_nham_3.png) | NORMAL | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Báo nhầm ca bình thường (dương tính giả) | ![](p4_gradcam_resnet50_bao_nham_4.png) | NORMAL | PNEUMONIA | 1.00 | _điền nhận xét_ |
| Sát ngưỡng quyết định | ![](p4_gradcam_resnet50_sat_nguong_1.png) | NORMAL | NORMAL | 0.50 | _điền nhận xét_ |
| Sát ngưỡng quyết định | ![](p4_gradcam_resnet50_sat_nguong_2.png) | NORMAL | PNEUMONIA | 0.52 | _điền nhận xét_ |
| Sát ngưỡng quyết định | ![](p4_gradcam_resnet50_sat_nguong_3.png) | NORMAL | NORMAL | 0.47 | _điền nhận xét_ |
| Sát ngưỡng quyết định | ![](p4_gradcam_resnet50_sat_nguong_4.png) | NORMAL | NORMAL | 0.47 | _điền nhận xét_ |
