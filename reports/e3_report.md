# Báo cáo E3: so sánh các phương pháp XAI

Sinh bằng `python -m crime_xai.reports.xai_report` từ kết quả Kaggle đã commit (`experiments/kaggle/e3_xai`, code `faf3f3b`, panel sha256 `1dfdbf38`). Hai mô hình được giải thích: XGBoost `e1_xgb_weighted_tuned` (commit `5c2e690`) và NAM-MLP tinh chỉnh `e2_nam_mlp_tuned` (commit `043f303`), cả hai train trên cùng panel. Thư viện: shap 0.54.1, lime 0.2.0.1.

## 1. Thiết kế

- **Mẫu giải thích:** 2.000 dòng của test 2019, mỗi tầng TP/FP/FN/TN 500 dòng. Tầng xác định theo top 5% ô mỗi tuần theo điểm XGBoost (dương tính là ô có vụ trong tuần).
- **Thang đo:** mọi giải thích tính trên logit trước bước hiệu chỉnh Platt, để đóng góp các biến cộng lại đúng bằng đầu ra của mô hình.
- **Background:** 100 dòng train. KernelSHAP không dùng L1, giữ đủ 78 biến; LIME dùng 5.000 mẫu nhiễu, ở hai chế độ: quartile (mặc định của thư viện) và liên tục.
- **Đáp án chuẩn:** NAM là mô hình cộng tính, nên SHAP đúng của biến i với background B là f_i(x_i) − trung bình f_i trên B. Mỗi explainer chạy trên NAM được so với giá trị này.
- **Top 10:** Jaccard@10 là độ trùng của tập 10 biến có |đóng góp| lớn nhất; đúng dấu@10 là tỷ lệ biến trong top 10 của tham chiếu có cùng dấu.

## 2. Trung thực so với đáp án chuẩn (NAM-MLP)

| Phương pháp | MAE | Pearson | Spearman | Jaccard@10 | Đúng dấu@10 |
|---|---|---|---|---|---|
| KernelSHAP | 0,0000 | 1,000 | 1,000 | 1,000 | 1,000 |
| LIME liên tục | 0,0072 | 0,905 | 0,782 | 0,693 | 0,972 |
| LIME quartile | 0,0226 | 0,701 | 0,754 | 0,411 | 0,991 |

![Trung thực theo tầng](figures/e3_ground_truth.png)

Điểm là trung bình trên các dòng của tầng; KTC 95% hẹp hơn kích thước điểm nên không thấy.

- **KernelSHAP trùng đáp án chuẩn** (MAE 0,0000). Đây là kiểm tra tính đúng của cài đặt hơn là một phát hiện: với mô hình cộng tính thuần, hàm giá trị của KernelSHAP là tuyến tính theo liên minh nên hồi quy có trọng số luôn khớp đúng, bất kể số mẫu. Phép thử này vì vậy không đo được sai số lấy mẫu của KernelSHAP; muốn đo cần một mô hình có tương tác mà vẫn biết đáp án đúng (NA2M đã purify).
- **LIME liên tục** khá sát (Pearson 0,90, Jaccard@10 0,69), còn **LIME quartile** chỉ trùng khoảng 4/10 biến top 10 với đáp án chuẩn. Chế độ quartile giải thích việc biến rơi vào cùng khoảng tứ phân vị với dòng được giải thích, không phải đóng góp của giá trị biến, nên bị lệch ngay cả trên một mô hình cộng tính.
- Dấu gần như luôn đúng (≥ 0,97), nên LIME sai chủ yếu ở độ lớn và thứ hạng, ít khi sai chiều.
- LIME quartile kém hơn ở FN/TN (Pearson 0,64) so với TP/FP (0,76): ở các dòng điểm thấp, đóng góp của các biến nhỏ và gần nhau, nên nhiễu của LIME chiếm tỷ trọng lớn hơn.

## 3. Đồng thuận cục bộ

So theo từng dòng giữa hai explainer, trung bình trên 2.000 dòng. Với NAM, KernelSHAP trùng đáp án chuẩn nên chỉ giữ các cặp với KernelSHAP.

| A | B | Spearman | Jaccard@10 | Đúng dấu@10 |
|---|---|---|---|---|
| XGBoost KernelSHAP | XGBoost TreeSHAP | 0,909 | 0,693 | 0,984 |
| XGBoost LIME quartile | XGBoost TreeSHAP | 0,660 | 0,534 | 0,973 |
| XGBoost LIME liên tục | XGBoost TreeSHAP | 0,727 | 0,574 | 0,985 |
| XGBoost LIME quartile | XGBoost KernelSHAP | 0,673 | 0,531 | 0,985 |
| XGBoost LIME liên tục | XGBoost KernelSHAP | 0,715 | 0,591 | 0,978 |
| XGBoost LIME liên tục | XGBoost LIME quartile | 0,669 | 0,560 | 0,949 |
| NAM-MLP LIME quartile | NAM-MLP KernelSHAP | 0,754 | 0,411 | 0,991 |
| NAM-MLP LIME liên tục | NAM-MLP KernelSHAP | 0,782 | 0,693 | 0,972 |
| NAM-MLP LIME liên tục | NAM-MLP LIME quartile | 0,654 | 0,380 | 0,887 |
| NAM-MLP đáp án chuẩn | XGBoost TreeSHAP | 0,718 | 0,550 | 0,970 |
| NAM-MLP KernelSHAP | XGBoost KernelSHAP | 0,740 | 0,579 | 0,990 |

- Trên XGBoost, KernelSHAP gần TreeSHAP (Spearman 0,91); phần lệch còn lại đến từ việc TreeSHAP dùng phân phối có điều kiện theo đường đi của cây, còn KernelSHAP dùng background độc lập. LIME cách xa cả hai.
- Hai mô hình khác nhau (XGBoost và NAM) có lời giải thích cục bộ gần nhau ở mức Spearman 0,74, cao hơn mức giữa LIME và SHAP trên cùng một XGBoost: chọn explainer làm thay đổi lời giải thích nhiều hơn chọn mô hình.

## 4. Deletion và insertion

150 dòng mỗi tầng. Lần lượt thay các biến theo thứ tự |đóng góp| giảm dần bằng giá trị background (25 dòng train) và đo logit trung bình. Deletion là diện tích dưới đường cong khi xoá dần (càng nhỏ càng tốt), insertion là khi thêm dần (càng lớn càng tốt). Logit của hai mô hình khác thang, chỉ so trong cùng một mô hình.

| Mô hình | Thứ tự xoá | Deletion ↓ | Insertion ↑ | Chênh lệch ↑ |
|---|---|---|---|---|
| XGBoost | TreeSHAP | -0,787 | 0,648 | 1,435 |
| XGBoost | KernelSHAP | -0,818 | 0,656 | 1,473 |
| XGBoost | LIME quartile | -0,751 | 0,562 | 1,313 |
| XGBoost | LIME liên tục | -0,743 | 0,585 | 1,329 |
| XGBoost | Thứ tự ngẫu nhiên | -0,044 | -0,035 | 0,010 |
| NAM-MLP | Đáp án chuẩn | -0,893 | 0,284 | 1,177 |
| NAM-MLP | LIME quartile | -0,834 | 0,225 | 1,059 |
| NAM-MLP | LIME liên tục | -0,846 | 0,237 | 1,083 |
| NAM-MLP | Thứ tự ngẫu nhiên | -0,293 | -0,315 | -0,022 |

![Deletion và insertion](figures/e3_removal.png)

- Mọi explainer đều tốt hơn thứ tự ngẫu nhiên rất xa. Trên XGBoost, KernelSHAP (1,47) và TreeSHAP (1,44) nhỉnh hơn LIME (1,31–1,33).
- Phép thử này dùng cùng background với KernelSHAP, nên có lợi cho KernelSHAP; kết quả thứ hạng nên đọc cùng mục 2.

## 5. Ổn định

25 dòng mỗi tầng. LIME chạy 10 seed, KernelSHAP 5 seed; NAM so giữa 5 thành viên ensemble; XGBoost train lại 5 seed với cùng tham số (ROC-AUC tuần 0,7326–0,7338). Giá trị là trung bình theo mọi cặp.

| Mô hình | Nguồn dao động | Spearman | Jaccard@10 | Đúng dấu@10 |
|---|---|---|---|---|
| XGBoost | LIME quartile, seed explainer | 0,700 | 0,688 | 0,972 |
| XGBoost | LIME liên tục, seed explainer | 0,906 | 0,848 | 0,999 |
| XGBoost | KernelSHAP, seed explainer | 0,960 | 0,940 | 1,000 |
| NAM-MLP | LIME quartile, seed explainer | 0,805 | 0,782 | 0,999 |
| NAM-MLP | LIME liên tục, seed explainer | 0,862 | 0,886 | 1,000 |
| NAM-MLP | KernelSHAP, seed explainer | 1,000 | 1,000 | 1,000 |
| NAM-MLP | Đáp án chuẩn, thành viên ensemble | 0,838 | 0,681 | 0,997 |
| XGBoost | TreeSHAP, seed train mô hình | 0,859 | 0,716 | 0,999 |

Xếp hạng độ quan trọng toàn cục giữa các seed hoặc thành viên, và xếp hạng của từng tuần test so với cả năm:

| Mô hình | Giữa seed/thành viên: Spearman [min; max] | Jaccard@10 | Từng tuần so với cả năm: Spearman [min; max] | Jaccard@10 |
|---|---|---|---|---|
| XGBoost | 0,982 [0,977; 0,987] | 0,773 | 0,984 [0,964; 0,996] | 0,801 |
| NAM-MLP | 0,824 [0,732; 0,894] | 0,643 | 0,982 [0,948; 0,999] | 0,851 |

- LIME quartile dao động mạnh theo seed (Spearman 0,70 trên XGBoost); KernelSHAP ổn định hơn nhiều (0,96).
- Bản thân mô hình cũng là nguồn dao động. XGBoost qua các seed train giữ xếp hạng toàn cục gần như nguyên (Spearman 0,977–0,987), nhưng giữa các thành viên NAM chỉ đạt 0,73–0,89. Một NAM đơn lẻ có đáp án chuẩn chính xác cho chính nó, nhưng đáp án đó thay đổi theo seed; ensemble làm trơn phần này, và shape function nên báo cáo kèm dải dao động giữa các thành viên.
- Xếp hạng theo từng tuần rất gần xếp hạng cả năm, nên lời giải thích toàn cục không phụ thuộc mùa.

## 6. Đồng thuận toàn cục

Spearman giữa các xếp hạng độ quan trọng trên 78 biến. Dấu * là tính trên 2.000 dòng của mục 1, còn lại tính trên toàn bộ test (EBM trên train).

![Đồng thuận toàn cục](figures/e3_global_agreement.png)

| Hạng | XGB gain | XGB permutation | XGB TreeSHAP | NAM chuẩn | EBM |
|---|---|---|---|---|---|
| 1 | `lag_52w` | `hist_mean` | `hist_mean` | `hist_mean` | `hist_mean` |
| 2 | `hist_mean` | `lu_res_multi` | `lu_res_multi` | `lu_res_multi` | `lu_res_multi` |
| 3 | `lag_26w` | `ring1_52w` | `ring1_52w` | `ring1_52w` | `lu_street_row` |
| 4 | `ring1_52w` | `lu_street_row` | `lag_52w` | `lag_52w` | `ring1_52w` |
| 5 | `ring1_26w` | `lag_52w` | `lu_street_row` | `renter_share` | `renter_share` |
| 6 | `lu_res_multi` | `lu_res_single` | `ring1_26w` | `lu_street_row` | `week_of_year` |
| 7 | `lag_12w` | `renter_share` | `renter_share` | `lu_transport_utility` | `vacancy` |
| 8 | `ring1_12w` | `median_income` | `ring2_4w` | `ring2_4w` | `ring2_4w` |
| 9 | `lu_street_row` | `lag_26w` | `lu_res_single` | `week_of_year` | `unemployment` |
| 10 | `ring2_4w` | `vacancy` | `lag_26w` | `lu_industrial` | `lu_transport_utility` |

- Ba thước đo của cùng một XGBoost (gain, permutation, TreeSHAP) chỉ đồng thuận 0,54–0,62. Gain thiên về biến được chia nhiều lần, permutation bị ảnh hưởng bởi các biến tương quan (bỏ một biến thì biến kia bù lại).
- TreeSHAP của XGBoost và EBM đồng thuận 0,89, cao hơn giữa ba thước đo của chính XGBoost. Hai mô hình học những quan hệ giống nhau; khác biệt trong bảng xếp hạng phần lớn đến từ thước đo.

## 7. Hiệu ứng của từng biến

Tám biến đứng đầu theo NAM. ALE và SHAP dependence tính trên 50.000 dòng test, chia 32 bin theo phân vị; tương quan có trọng số theo số dòng mỗi bin. ALE của NAM trùng shape function (tương quan 1,000) nên không vẽ riêng.

| Biến | ALE ↔ SHAP dep. (XGB) | ALE XGB ↔ shape NAM | SHAP dep. XGB ↔ shape NAM |
|---|---|---|---|
| `hist_mean` | 0,986 | 0,958 | 0,936 |
| `lu_res_multi` | 0,998 | 0,855 | 0,856 |
| `ring1_52w` | 0,992 | 0,910 | 0,936 |
| `lag_52w` | 0,987 | 0,992 | 0,965 |
| `renter_share` | 0,998 | 0,901 | 0,905 |
| `lu_street_row` | 0,993 | 0,935 | 0,946 |
| `lu_transport_utility` | 0,991 | 0,716 | 0,732 |
| `ring2_4w` | 0,998 | 0,992 | 0,986 |

![Hiệu ứng](figures/e3_effects.png)

- Trong cùng XGBoost, ALE và SHAP dependence gần như trùng nhau.
- Giữa XGBoost và NAM, hình dạng hiệu ứng khớp tốt (tương quan ≥ 0,9) ở các biến lịch sử crime. Lệch nhiều nhất ở `lu_transport_utility` và `lu_res_multi`, và chủ yếu ở bin cuối: bin này rộng nhưng chỉ chứa khoảng một nửa số dòng của các bin khác; XGBoost giữ hằng số ở đó, còn NAM tiếp tục giảm. Với `lu_transport_utility`, khoảng 2/3 dòng panel bằng 0, nên phần lớn đường cong được ước lượng từ phần đuôi ít dữ liệu.
- Mỗi điểm trên hình đặt ở cận trên của bin, nên đoạn thẳng cuối kéo dài qua cả bin rộng cuối cùng và trông dốc hơn thực tế.

## 8. Hạn chế

- Đáp án chuẩn chỉ có cho mô hình cộng tính, nên chưa kiểm tra được KernelSHAP khi có tương tác; NA2M đã purify là bước tiếp theo.
- Deletion/insertion dùng cùng background với KernelSHAP.
- Mẫu giải thích chọn theo điểm XGBoost, nên tầng TP/FP/FN/TN của NAM chỉ xấp xỉ.
- Tổng thời gian chạy 2,9 giờ trên GPU Kaggle, phần lớn cho KernelSHAP và LIME trên NAM.
