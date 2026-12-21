# Báo cáo E1–E2: XGBoost và các mô hình glass-box

Sinh bằng `python -m crime_xai.reports.model_report` từ kết quả Kaggle đã commit (`experiments/kaggle/e1_v2`, `experiments/kaggle/e2_ebm`, `experiments/kaggle/e2_nam`, `experiments/kaggle/e2_tuning`). Mọi mô hình train trên cùng panel (sha256 `1dfdbf38`), chia train 2015–2017, val 2018, test 2019.

## 1. Hiệu năng trên test 2019

ROC-AUC tuần là trung bình ROC-AUC của từng tuần; HR@k là tỷ lệ số vụ rơi vào k% ô có điểm cao nhất của tuần (%), PAI@20 là HR@20 chia cho 20%. KTC 95% từ bootstrap ghép cặp theo tuần test (cùng một bộ tuần cho mọi mô hình).

| Mô hình | ROC-AUC tuần [KTC 95%] | PR-AUC | HR@5 | HR@10 | HR@15 | HR@20 | PAI@20 | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| LR | 0,726 [0,720; 0,733] | 0,0360 | 21,5 | 33,4 | 41,9 | 49,5 | 2,47 | 0,0107 | 0,0021 |
| XGBoost undersample + Platt | 0,733 [0,726; 0,741] | 0,0365 | 22,2 | 33,5 | 42,7 | 49,9 | 2,50 | 0,0107 | 0,0015 |
| XGBoost scale_pos_weight | 0,733 [0,725; 0,740] | 0,0371 | 21,9 | 33,4 | 42,1 | 50,1 | 2,51 | 0,0107 | 0,0015 |
| EBM | 0,733 [0,726; 0,741] | 0,0365 | 22,1 | 33,9 | 42,7 | 50,3 | 2,51 | 0,0107 | 0,0023 |
| NAM-ExU | 0,722 [0,714; 0,729] | 0,0354 | 20,9 | 32,5 | 40,9 | 48,4 | 2,42 | 0,0108 | 0,0017 |
| NAM-ExU, tinh chỉnh | 0,728 [0,721; 0,735] | 0,0365 | 21,4 | 33,7 | 42,1 | 49,6 | 2,48 | 0,0107 | 0,0014 |
| NAM-MLP | 0,733 [0,726; 0,740] | 0,0371 | 21,8 | 34,0 | 42,8 | 50,4 | 2,52 | 0,0107 | 0,0014 |
| NAM-MLP, tinh chỉnh | 0,732 [0,725; 0,739] | 0,0373 | 22,3 | 34,1 | 42,5 | 50,3 | 2,51 | 0,0107 | 0,0014 |
| NA2M | 0,734 [0,727; 0,741] | 0,0372 | 21,9 | 34,0 | 42,9 | 50,2 | 2,51 | 0,0107 | 0,0014 |
| P1 (Ghent, số trong bài) | 0,78 | – | 21 | 36 | 49 | 58 | – | – | – |

Chênh lệch so với XGBoost scale_pos_weight (mốc E1), KTC 95%; in đậm khi khoảng không chứa 0:

| Mô hình | ROC-AUC tuần | PR-AUC | HR@10 (điểm %) | HR@20 (điểm %) |
|---|---|---|---|---|
| LR | **-0,006 [-0,009; -0,004]** | **-0,0011 [-0,0018; -0,0002]** | 0,0 [-0,7; 0,7] | -0,7 [-1,6; 0,3] |
| XGBoost undersample + Platt | 0,001 [-0,001; 0,002] | **-0,0006 [-0,0013; -0,0000]** | 0,1 [-0,4; 0,7] | -0,2 [-0,8; 0,4] |
| EBM | 0,001 [-0,001; 0,002] | -0,0006 [-0,0012; 0,0000] | 0,5 [-0,1; 1,1] | 0,1 [-0,5; 0,8] |
| NAM-ExU | **-0,011 [-0,014; -0,008]** | **-0,0017 [-0,0026; -0,0008]** | -0,9 [-1,8; 0,0] | **-1,7 [-2,7; -0,6]** |
| NAM-ExU, tinh chỉnh | **-0,005 [-0,007; -0,002]** | -0,0006 [-0,0014; 0,0002] | 0,4 [-0,3; 1,0] | -0,5 [-1,4; 0,4] |
| NAM-MLP | 0,000 [-0,002; 0,002] | 0,0000 [-0,0007; 0,0007] | 0,6 [-0,0; 1,3] | 0,3 [-0,4; 1,1] |
| NAM-MLP, tinh chỉnh | -0,000 [-0,002; 0,002] | 0,0002 [-0,0003; 0,0008] | **0,8 [0,1; 1,4]** | 0,1 [-0,6; 0,9] |
| NA2M | 0,002 [-0,000; 0,003] | 0,0001 [-0,0005; 0,0007] | **0,7 [0,1; 1,3]** | 0,0 [-0,6; 0,8] |

![Chênh lệch ROC-AUC tuần](figures/e2_roc_auc_diff.png)

## 2. So với P1

Khoảng cách với P1 (ROC-AUC 0,78) không nên đọc là chênh lệch về mô hình: P1 dùng dữ liệu Ghent của cảnh sát, toạ độ chính xác, 1.859 ô; dữ liệu Chicago chỉ định vị ở mức block, 10.470 ô, và bộ biến chỉ có 35/76 biến tương đương với P1 (xem `reports/p1_feature_mapping.md`). Bốn mô hình khác hẳn nhau cùng dừng ở khoảng 0,73, nên giới hạn nằm ở dữ liệu và bộ biến hơn là ở loại mô hình.

## 3. Ablation theo nhóm biến (E1, panel v1)

XGBoost `scale_pos_weight` với tham số đã tinh chỉnh giữ cố định, bỏ lần lượt từng nhóm biến. Mức giảm là cận dưới của tầm quan trọng vì các nhóm tương quan bù cho nhau. Kết quả này dẫn tới panel v2 (thêm `hist_mean` và các cửa sổ lịch sử của P1).

| Biến thể | Số biến | ROC-AUC tuần | Chênh lệch [KTC 95%] | HR@20 |
|---|---|---|---|---|
| Đủ 55 biến | 55 | 0,729 | – | 49,4 |
| Đủ biến + hist_mean | 56 | 0,733 | 0,0044 [0,0026; 0,0064] | 49,9 |
| Bỏ lịch sử crime | 44 | 0,719 | -0,0100 [-0,0125; -0,0075] | 47,7 |
| Bỏ sử dụng đất | 44 | 0,720 | -0,0087 [-0,0108; -0,0066] | 48,6 |
| Bỏ thời gian, thời tiết | 50 | 0,730 | 0,0009 [-0,0004; 0,0021] | 49,7 |
| Bỏ ACS | 49 | 0,726 | -0,0026 [-0,0042; -0,0011] | 48,9 |
| Bỏ POI OSM | 43 | 0,726 | -0,0027 [-0,0039; -0,0015] | 49,0 |
| Bỏ giấy phép KD | 47 | 0,728 | -0,0007 [-0,0018; 0,0002] | 49,4 |
| Bỏ hình thái đô thị | 53 | 0,728 | -0,0008 [-0,0017; 0,0001] | 49,0 |
| Chỉ lịch sử crime | 11 | 0,684 | -0,0451 [-0,0510; -0,0397] | 45,6 |
| Chỉ lịch sử crime + hist_mean | 12 | 0,719 | -0,0102 [-0,0139; -0,0063] | 49,6 |

## 4. Độ quan trọng và shape function

Mười biến hoặc term đứng đầu theo từng mô hình (XGBoost: mean |SHAP| trên test; EBM: mean |score| trên train; NAM: mean |f| trên test sau khi trừ trung bình trên train):

| Hạng | XGBoost (SHAP) | EBM | NAM-MLP, tinh chỉnh | NAM-MLP | NA2M |
|---|---|---|---|---|---|
| 1 | `hist_mean` | `hist_mean` | `hist_mean` | `hist_mean` | `lu_res_multi` |
| 2 | `lu_res_multi` | `lu_res_multi` | `lu_res_multi` | `lu_res_multi` | `hist_mean` |
| 3 | `ring1_52w` | `lu_street_row` | `ring1_52w` | `ring1_52w` | `lu_street_row` |
| 4 | `lag_52w` | `ring1_52w` | `lag_52w` | `lag_52w` | `renter_share` |
| 5 | `lu_street_row` | `renter_share` | `renter_share` | `lu_street_row` | `lu_res_single` |
| 6 | `ring1_26w` | `week_of_year` | `lu_street_row` | `renter_share` | `ring1_52w` |
| 7 | `renter_share` | `vacancy` | `ring2_4w` | `ring2_4w` | `lag_52w` |
| 8 | `ring2_4w` | `lu_res_single & lu_res_multi` | `lu_transport_utility` | `lu_transport_utility` | `week_of_year` |
| 9 | `lu_res_single` | `hist_mean & lu_street_row` | `week_of_year` | `week_of_year` | `ring2_4w` |
| 10 | `lag_26w` | `ring2_4w` | `ring1_26w` | `median_income` | `lu_res_single & lu_res_multi` |

Shape function của sáu biến đứng đầu theo NAM-MLP, tinh chỉnh: đường xanh là trung bình của 5 thành viên ensemble, dải mờ là ±1 độ lệch chuẩn giữa các thành viên; EBM vẽ theo bin. Mỗi đường được trừ trung bình của nó trên lưới phân vị của train, nên chỉ so được hình dạng, không so được mức. Ở hai đầu trục dữ liệu thưa, dải bất định của NAM rộng ra và hai mô hình có thể lệch nhau.

![Shape function](figures/e2_shapes.png)
