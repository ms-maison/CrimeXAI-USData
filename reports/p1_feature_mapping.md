# Ánh xạ 76 biến của P1 (Ghent) sang panel Chicago

Nguồn: phụ lục A, phần tài liệu bổ sung của Khalfa, Theinert & Hardyns (2025), *Computational Urban Science* 5:27. Panel Chicago được so sánh là bản dựng từ commit `13ba01d` (Kaggle Dataset v1), gồm 55 biến.

Trạng thái:

- **tương đương**: cùng khái niệm, có thể khác nguồn hoặc đơn vị;
- **gần đúng**: có biến thay thế nhưng định nghĩa khác;
- **thiếu**: chưa có trong panel nhưng tạo được từ dữ liệu ở Chicago;
- **không áp dụng**: Chicago không có đối tượng tương ứng.

## 1. Tóm tắt

| Nhóm (P1) | Số biến P1 | Tương đương | Gần đúng | Thiếu | Không áp dụng |
|---|---|---|---|---|---|
| Lịch sử crime | 20 | 10 | 0 | 10 | 0 |
| Kinh tế–xã hội | 12 | 4 | 3 | 5 | 0 |
| Sử dụng đất | 10 | 5 | 5 | 0 | 0 |
| POI: mật độ và khoảng cách | 16 | 10 | 0 | 6 | 0 |
| POI: chỉ khoảng cách | 11 | 4 | 1 | 5 | 1 |
| Hình thái đô thị | 2 | 0 | 2 | 0 | 0 |
| Thời tiết | 5 | 2 | 0 | 3 | 0 |
| **Tổng** | **76** | **35** | **11** | **29** | **1** |

40 trong 55 cột của panel Chicago ứng với biến của P1. 15 cột còn lại P1 không có: `ring2_{1,2,4}w`, `week_of_year`, `holiday`, `prcp_mm`, `renter_share`, `vacancy`, `dist_liquor_store`, `cnt_liquor_store`, `lu_street_row`, và `cnt_` của trường học, đồn cảnh sát, ga tàu, trạm xe buýt (P1 chỉ dùng khoảng cách cho 4 loại này). Bảng của P1 không có biến mùa vụ nào, dù phần thân bài có nhắc tới mùa vụ.

## 2. Lịch sử crime

`inc_kw` của P1 là số vụ trong ô ở k tuần trước, giống `lag_kw` của panel (tổng k tuần trước tuần t). `_neighbor` là các ô kề, tức vòng 1 (`ring1_`). `average_kw` = `inc_kw` / k, nên với cây quyết định và với LR sau chuẩn hoá, biến này không thêm thông tin khi đã có `inc_kw` cùng cửa sổ.

| Biến P1 | Chicago | Trạng thái |
|---|---|---|
| `inc_1w`, `inc_2w`, `inc_4w`, `inc_8w` | `lag_1w`, `lag_2w`, `lag_4w`, `lag_8w` | tương đương |
| `inc_1y` | `lag_52w` | tương đương |
| `inc_3w`, `inc_12w`, `inc_26w` | — | thiếu (thêm vào `crime_history.lag_weeks`) |
| `average_4w`, `average_1y` | `lag_4w` / 4, `lag_52w` / 52 | tương đương (chỉ khác thang đo) |
| `average_12w`, `average_26w` | — | thiếu (đi kèm `inc_12w`, `inc_26w`) |
| `inc_1w_neighbor`, `inc_2w_neighbor`, `inc_4w_neighbor` | `ring1_1w`, `ring1_2w`, `ring1_4w` | tương đương |
| `inc_3w_neighbor`, `inc_8w_neighbor`, `inc_12w_neighbor`, `inc_26w_neighbor`, `inc_1y_neighbor` | — | thiếu (thêm vào `crime_history.ring_weeks`) |

## 3. Kinh tế–xã hội

P1 lấy từ dữ liệu mở của chính quyền Flanders, cấp khu phố. Chicago dùng ACS 5 năm 2015–2019, cấp block group, nội suy theo diện tích về ô.

| Biến P1 | Chicago | Trạng thái |
|---|---|---|
| `pop_dens` | `pop_density` | tương đương |
| `unemployed` | `unemployment` | tương đương |
| `med_inc` | `median_income` | tương đương |
| `ethn_diversity` | `diversity` (1 − Σ tỷ lệ² theo chủng tộc/sắc tộc) | tương đương |
| `18_24_year`, `25_64_year`, `65_year` | — | thiếu (ACS B01001) |
| `same_address` | — | thiếu (ACS B07003, cùng nhà 1 năm trước) |
| `single` | — | thiếu (ACS B11001, hộ một người) |
| `belgian`, `eu`, `non_eu` | — | gần đúng: chỉ có thể thay bằng tỷ lệ sinh ở nước ngoài (ACS B05002); không có cách chia EU / ngoài EU tương ứng |

Các biến về nguồn gốc dân cư là đặc trưng nhạy cảm trong dự báo tội phạm: chúng có thể khiến mô hình gán rủi ro theo thành phần dân cư. Nếu thêm tỷ lệ sinh ở nước ngoài thì nên báo cả kết quả khi có và khi không có biến này.

## 4. Sử dụng đất

P1 có 10 lớp, gộp từ 17 lớp. Chicago dùng 11 lớp CMAP 2015, chia theo cách khác: nhà ở tách thành nhà đơn lập và nhà nhiều hộ, công viên gộp chung với không gian mở.

| Biến P1 | Chicago | Trạng thái |
|---|---|---|
| `residential` | `lu_res_single` + `lu_res_multi` | tương đương |
| `industry` | `lu_industrial` | tương đương |
| `commercial` | `lu_commercial` | tương đương |
| `transport` | `lu_transport_utility` | tương đương |
| `water` | `lu_water` | tương đương |
| `services` | `lu_institutional` | gần đúng |
| `recreation`, `green` | `lu_open_space` (gộp cả hai) | gần đúng |
| `other_unbuild` | `lu_vacant` | gần đúng |
| `other_build` | `lu_mixed_use` | gần đúng (yếu: CMAP không có lớp "đất xây dựng khác") |

`lu_street_row` (lòng đường) không có lớp tương ứng trong P1.

## 5. POI

Theo phần thân bài, mật độ của P1 là hàm mật độ (KDE). Panel Chicago dùng `cnt_` (số điểm trong bán kính 400 m) và `dist_` (khoảng cách tới điểm gần nhất). Bar, nhà hàng và cửa hàng lấy từ giấy phép kinh doanh, không lấy từ OSM, vì OSM năm 2018 thưa hơn hẳn ở các khu thu nhập thấp.

| Biến P1 | Chicago | Trạng thái |
|---|---|---|
| `dens_bank`, `dist_bank` | `cnt_bank_atm`, `dist_bank_atm` | tương đương |
| `dens_hotel`, `dist_hotel` | `cnt_hotel`, `dist_hotel` | tương đương |
| `dens_nightclubs`, `dist_nightclub` | `cnt_bar`, `dist_bar` | tương đương |
| `dens_restaurant`, `dist_rest` | `cnt_food`, `dist_food` | tương đương |
| `dens_shops`, `dist_shops` | `cnt_shop`, `dist_shop` | tương đương |
| `dens_gas`, `dist_gas` | — | thiếu (OSM `amenity=fuel`, hoặc giấy phép "Filling Station") |
| `dens_gym`, `dist_gym` | — | thiếu (OSM `leisure=fitness_centre`; dễ bị thưa ở khu thu nhập thấp) |
| `dens_hairdresser`, `dist_hairdresser` | — | thiếu (OSM `shop=hairdresser`; cùng vấn đề độ phủ) |
| `dist_education` | `dist_school` | tương đương |
| `dist_police` | `dist_police` | tương đương |
| `dist_train` | `dist_rail_station` (Metra và CTA 'L') | tương đương |
| `dist_bus` | `dist_bus_stop` | tương đương |
| `dist_retail` | `dist_shop` (P1 tách cửa hàng thường và bán lẻ) | gần đúng |
| `dist_firestation` | — | thiếu (OSM `amenity=fire_station`) |
| `dist_hosp` | — | thiếu (OSM `amenity=hospital`) |
| `dist_library` | — | thiếu (OSM `amenity=library`) |
| `dist_publicbuild` | — | thiếu (OSM `amenity=townhall`, `office=government`) |
| `dist_highway` | — | thiếu (OSM `highway=motorway`) |
| `dist_tram` | — | không áp dụng (Chicago không có tàu điện mặt đất; 'L' đã tính trong `dist_rail_station`) |

## 6. Hình thái đô thị

| Biến P1 | Chicago | Trạng thái |
|---|---|---|
| `function_mix` | `landuse_mix` (EPA SLD D2A_EPHHM, entropy việc làm–hộ gia đình) | gần đúng |
| `street_connect` | `intersection_density` (EPA SLD D3B) | gần đúng |

## 7. Thời tiết

P1 dùng OpenWeather; Chicago dùng trạm O'Hare (NOAA GSOD cho nhiệt độ và độ ẩm, GHCN-Daily cho lượng mưa).

| Biến P1 | Chicago | Trạng thái |
|---|---|---|
| `temp` | `temp_c` | tương đương |
| `humidity` | `rh` | tương đương |
| `dew_point` | — | thiếu (cột DEWP của GSOD, đã có trong dữ liệu thô) |
| `pressure` | — | thiếu (cột SLP của GSOD) |
| `wind_speed` | — | thiếu (cột WDSP của GSOD) |

## 8. Lưu ý khi so sánh với P1

- P1 không mô tả `_neighbor` là 4 hay 8 ô kề; bảng trên giả định 8 ô (vòng 1 của panel).
- Dữ liệu công khai của Chicago chỉ định vị ở mức block để bảo vệ nạn nhân, còn P1 dùng dữ liệu cảnh sát. Ở ô 200 m, sai số này làm nhoè cả tín hiệu lặp lại tại chỗ lẫn tín hiệu từ ô kề. Vì vậy một phần chênh lệch hiệu năng không do bộ biến gây ra.
- P1 có 1.859 ô (Ghent), panel Chicago có 10.470 ô; hai bên có tỷ lệ dương gần bằng nhau (1,51%).

## 9. Đề xuất cho panel v2

Mục tiêu chính là tái lập P1, nên ưu tiên các biến lấp được bằng dữ liệu đã có:

1. **Lịch sử crime**: thêm `lag_{3,12,26}w` và `ring1_{3,8,12,26,52}w`. Chỉ cần sửa `configs/data.yaml`. Các cửa sổ này nằm trong khoảng 1–52 tuần mà panel đã có, nên mức cải thiện hiệu năng có thể nhỏ; lý do chính để thêm là cho bộ biến sát với P1. `average_*` bỏ qua vì chỉ là thang đo khác của `inc_*`.
2. **Thời tiết**: `dew_point`, `pressure`, `wind_speed` lấy từ file GSOD đã có.
3. **POI hạ tầng từ OSM** (file 2018 đã có): trạm xăng, trạm cứu hoả, bệnh viện, thư viện, công sở, đường cao tốc. Phòng gym và tiệm cắt tóc nên cân nhắc riêng, vì OSM ở Chicago năm 2018 có độ phủ không đều giữa các khu.
4. **ACS**: 3 nhóm tuổi, tỷ lệ cùng nhà 1 năm trước, tỷ lệ hộ một người và (xem mục 3) tỷ lệ sinh ở nước ngoài. Cần tải lại bằng Census API key.

Làm đủ 4 bước thì panel có khoảng 83 biến (55 + 8 + 3 + 11 + 6) và phủ 75/76 biến của P1; chỉ còn `dist_tram` không áp dụng. `average_*` được coi là phủ qua `lag_*`, và 11 biến vẫn chỉ là gần đúng.

Ngoài P1, nên thử một biến lịch sử dài hơn 52 tuần, ví dụ số vụ trung bình mỗi tuần của ô từ đầu dữ liệu đến trước tuần t. Biến này tách riêng thành một phân tích độ nhạy, để bảng tái lập vẫn dùng đúng bộ biến kiểu P1.
