# RA-CPL — Học dự đoán liên phương thức có xét độ tin cậy để lập bản đồ mặt nước trong sự kiện lũ với ít dữ liệu gán nhãn

*Reliability-Aware Cross-Modal Predictive Learning for Label-Efficient Water Mapping during Flood Events*

- **Huấn luyện:** radar S1 (VV/VH), quang học S2 ghép cặp, chất lượng ảnh, thời điểm chụp và một phần nhỏ nhãn nước.
- **Vận hành:** chỉ cần radar S1 (VV/VH). Đầu ra gồm xác suất nước, mặt nạ nước và diện tích theo đơn vị hành chính để đưa vào WebAtlas.

## 1. Phương pháp

```
                 ┌──────────── Bước 1+2: tiền huấn luyện (KHÔNG nhãn) ────────────┐
 S1 (bị che ô) ─▶ E_radar ─▶ Predictor_x ─▶ ẑ_o ──┐
                                                  ├─ L_cross = Σ w·‖ẑ_o − LN(z_o)‖² / Σ w
 S2 (đầy đủ)  ─▶ E_opt^EMA (stop-grad) ─▶ z_o ────┘
                     ▲ EMA                     w = w_q(mây, bóng, nodata) · w_t(Δt, biên nước)
 S2 (bị che ô) ─▶ E_opt ─▶ Predictor_o ─▶ L_intra (+ VICReg-var)     + L_idx (MNDWI theo ô)
                 └────────────────────────────────────────────────────────────────┘
                 Bước 3: E_radar + U-Net, BCE + Dice, 10/25/100% nhãn → chỉ radar khi vận hành
```

**Trọng số độ tin cậy** ([ra_cpl/reliability.py](ra_cpl/reliability.py)), tính cho pixel *x* của cặp *i*:

- Chất lượng: w_q(x) = q(x)^α. Trong đó q là độ quang của ảnh quang học (mây, bóng mây, nodata), lấy từ mặt nạ có sẵn hoặc ước lượng heuristic.
- Thời gian: w_t(x) = exp(−Δt/τ_g) · [1 − b(x)(1 − exp(−Δt/τ_b))]. Trong đó b(x) là vùng biên nước/đất, tính từ MNDWI. Đây là nơi mặt nước thay đổi nhiều nhất khi lũ lên hoặc rút, nên trọng số ở biên giảm nhanh hơn ở các vùng còn lại.
- Trọng số của mỗi ô token là trung bình w(x) trong ô. Radar được yêu cầu dự đoán cả ô bị che (suy luận không gian) lẫn ô nhìn thấy (dịch chéo phương thức, trọng số `visible_weight`).

Các chế độ đã cài sẵn để so sánh/ablation: `uniform`, `hard` (lọc cứng), `adaptive` (dựa trên mất mát, kiểu học với tương ứng nhiễu), `quality`, `temporal`, `full` (RA-CPL), `full_adaptive`.

## 2. Cài đặt

```bash
pip install -r requirements.txt      # torch, numpy, pyyaml, rasterio, geopandas
python scripts/run_experiments.py --config configs/synthetic_smoke.yaml --root runs/smoke --modes uniform full --fractions 0.25 --seeds 0
```
Lệnh thứ hai chạy toàn bộ quy trình trên **dữ liệu tổng hợp** (CPU, vài phút). Lệnh này chỉ để kiểm tra mã. **Không báo cáo các số này.**

## 3. Dữ liệu

| Bộ | Vai trò | Ghi chú |
|---|---|---|
| Sen1Floods11 (hand-labeled, 446 chip 512²) | tinh chỉnh + kiểm tra | `train/valid/test` + **`bolivia`** (sự kiện không xuất hiện trong huấn luyện), dùng để đánh giá chuyển sang sự kiện mới |
| S1S2-Water (~165 GB) | tiền huấn luyện (cặp S1–S2) + kiểm tra chéo bộ | chỉ cắt 10.000–20.000 ô 256² |
| Copernicus Data Space (Việt Nam) | minh họa vận hành | chỉ cần S1 |

```bash
# Sen1Floods11: phần có nhãn tay ~1,75 GB, không cần gsutil, chạy lại để tải tiếp khi bị ngắt
python scripts/download_sen1floods11.py --out data/sen1floods11
# S1S2-Water: KHÔNG cần tải cả 6 zip (~165 GB). Script đọc bên trong zip trên Zenodo (HTTP Range)
# và chỉ tải các cảnh được chọn (~2–3,4 GB/cảnh, đã bỏ DEM)
python scripts/download_s1s2water.py --out data/s1s2water --list            # xem 65 cảnh -> scenes.csv
python scripts/download_s1s2water.py --out data/s1s2water --max-scenes 16   # ~43 GB, đa dạng lớp phủ/Δt
python scripts/prepare_s1s2water.py --root data/s1s2water --out data/s1s2water_tiles --max-tiles 15000
```
Đặc điểm S1S2-Water (đã kiểm tra trên bản v1.0.1):
- **S1 thật khác README gốc**: README ghi "int16, dB×100, 10 m", nhưng file tải về là `uint16`, lưới **29 m** (3786² px), 0 = không có dữ liệu. Từ phân bố nước/đất (VV 192 so với 268 DN) suy ra **dB ≈ DN/10 − 40**: đất ≈ −13 dB, nước ≈ −18…−21 dB. Đây là suy luận thực nghiệm; có thể ghi đè bằng `--s1-encoding a,b`. Script in trung vị VV đất/nước của từng cảnh để kiểm tra.
- S2 có 6 băng (B2,B3,B4,B8,B11,B12)×10000 ở lưới 10 m. Mặc định (`--grid s1`) cắt ô trên lưới S1 gốc 29 m (S2 lấy trung bình xuống), vì nội suy S1 lên 10 m không thêm thông tin radar. Mỗi cảnh cho tối đa ~196 ô 256², nên cần khoảng 50–65 cảnh để có 10.000–12.000 ô. `--grid s2` cho nhiều ô hơn nhưng radar bị phóng to.
- Tốc độ Zenodo đo được chỉ ~0,2–0,4 MB/s (mỗi cảnh ~1,8–3,4 GB, tức 1,5–3 giờ). Các file trong zip được nén deflate nên không tải song song một file được. Nên chạy nền qua đêm; lệnh chạy lại sẽ bỏ qua file đã xong.
- Có **hai mặt nạ nước riêng** cho ngày chụp S1 (`s1_msk`, dùng làm nhãn radar) và ngày chụp S2 (`s2_msk`). Cột `s1s2_disagree` trong `index.csv` là tỉ lệ pixel hai mặt nạ bất đồng, tức **mức không khớp thật** của cặp ảnh. Có thể dùng để kiểm chứng trọng số độ tin cậy (tương quan với trọng số, AUROC).
- Split train/val/test lấy theo `meta.json` của bộ dữ liệu, chia theo cảnh.
- **Cả 65 cảnh đều có `flood=False`**: đây là bộ mặt nước nói chung, không phải ảnh sự kiện lũ. Bộ này dùng cho tiền huấn luyện và kiểm tra chéo bộ; đánh giá lũ chính vẫn là Sen1Floods11.
- Δt dao động **0–22 ngày** (Sen1Floods11 chỉ 0–2 ngày theo sự kiện), nên đây là nguồn chính để chứng minh vai trò của trọng số thời gian.

⚠️ Cần kiểm tra thêm:
- Δt của Sen1Floods11 đọc tự động từ `Sen1Floods11_Metadata.geojson` (theo sự kiện). Có thể ghi đè bằng `dt_csv` (cột `chip` hoặc `event`, `dt_days`).
- Thống kê chuẩn hoá trong [ra_cpl/data/common.py](ra_cpl/data/common.py) (`S1_MEAN/S2_MEAN...`) là giá trị xấp xỉ. Nên tính lại trên tập train.
- Nếu có mặt nạ mây (SCL, s2cloudless), dùng `data.quality_source=mask` hoặc `mask_and_heuristic` thay cho heuristic.

## 4. Quy trình chạy

```bash
# Bước 1+2: tiền huấn luyện (mỗi chế độ trọng số một lần)
python scripts/pretrain.py --config configs/default.yaml --out runs/main/pretrain_full --dump-pair-stats
# Bước 3: tinh chỉnh với 10% nhãn, seed 0
python scripts/finetune.py --config configs/default.yaml --pretrained runs/main/pretrain_full/racpl_full.pt \
    --set finetune.label_fraction=0.1 --seed 0 --out runs/main/ft_full_f0.1_s0
# Hoặc toàn bộ lưới: 8 phương pháp × {10,25,100}% × 3 seed, kèm bảng results.md
python scripts/run_experiments.py --config configs/default.yaml --root runs/main
# Baseline Otsu; kiểm định ghép cặp
python scripts/baseline_otsu.py --config configs/default.yaml
python scripts/compare_runs.py --a runs/main/ft_uniform_f0.1_s*/chips_bolivia.csv --b runs/main/ft_full_f0.1_s*/chips_bolivia.csv
# Chuyển chéo bộ dữ liệu
python scripts/evaluate.py --checkpoint runs/main/ft_full_f0.1_s0/best.pt --dataset s1s2water --split test
```

## 5. Vận hành tại Việt Nam → WebAtlas

1. Tải S1 GRD IW từ dataspace.copernicus.eu và xử lý **giống cách xử lý của Sen1Floods11** (tương tự GEE `S1_GRD`). Dùng SNAP `gpt` theo thứ tự `Apply-Orbit-File → ThermalNoiseRemoval → Remove-GRD-Border-Noise → Calibration (σ⁰) → Terrain-Correction (10 m) → LinearToFromdB`, **không lọc speckle** để phân bố dữ liệu khớp với lúc huấn luyện. Kết quả là GeoTIFF 2 băng VV, VH.
2. Chạy suy luận:
```bash
python scripts/infer.py --checkpoint runs/main/ft_full_f1.0_s0/best.pt --s1 data/vn/S1_event_db.tif \
    --admin data/vn/gadm41_VNM_2.json --admin-name NAME_2 --admin-id GID_2 --out-dir out/event --vectorize \
    [--permanent-water data/jrc_occurrence.tif] [--pre-event-s1 data/vn/S1_pre_db.tif]
```
Đầu ra: `*_water_prob.tif` (float32, có overview), `*_water_mask.tif`, `*_admin_stats.csv/.geojson` (km², EPSG:4326), `*_water.geojson`, `*_summary.json`. Diện tích pixel được tính chính xác cho cả CRS địa lý lẫn CRS phẳng.

### 5b. Đánh giá zero-shot tại Việt Nam (tổng quát hoá miền, E7)

Mô hình chỉ huấn luyện bằng Sen1Floods11 và S1S2-Water, rồi áp dụng thẳng cho lũ ở Việt Nam mà không có nhãn hay tinh chỉnh nào. Các sự kiện khai báo trong [configs/vietnam_events.yaml](configs/vietnam_events.yaml): Quảng Bình 10/2020, Hà Tĩnh 10/2020, ĐBSCL (An Giang–Đồng Tháp) 9/2018. **Cần đối chiếu khung thời gian với báo cáo thiên tai trước khi công bố.**

```bash
# 1) Tìm ảnh và ghép cặp S1–S2 trước/trong lũ (không cần tài khoản)
python scripts/vn_search_pairs.py --events configs/vietnam_events.yaml --out data/vn
# 2) Tải ảnh đã xử lý sẵn qua Sentinel Hub của CDSE. Cần OAuth client (Dashboard -> User settings -> OAuth clients)
$env:CDSE_CLIENT_ID="..."; $env:CDSE_CLIENT_SECRET="..."      # PowerShell; không ghi vào mã
python scripts/vn_fetch.py --root data/vn --dry-run              # xem danh sách ảnh và ước tính PU
python scripts/vn_fetch.py --root data/vn                        # ~7.300 PU cho cả 3 sự kiện
# 3) Đánh giá zero-shot, so sánh nhiều mô hình và baseline Otsu
python scripts/vn_zeroshot.py --root data/vn --out out/vn_zeroshot --otsu --save-maps     --model scratch=runs/main/ft_scratch_f1.0_s0/best.pt uniform=runs/main/ft_uniform_f1.0_s0/best.pt full=runs/main/ft_full_f1.0_s0/best.pt
python scripts/compare_runs.py --a out/vn_zeroshot/chips_uniform.csv --b out/vn_zeroshot/chips_full.csv
```

- **Xử lý S1**: σ⁰ ellipsoid, nắn chỉnh địa hình bằng DEM Copernicus 30 m, không lọc speckle, đổi sang dB. Như vậy tương đương GEE `S1_GRD`, cách Sen1Floods11 được tạo, và không cần SNAP. Ảnh trả về dạng UINT16 mã hoá dB để tốn một nửa PU, rồi được giải mã lại thành float32.
- **Hạn mức**: CDSE miễn phí 10.000 PU/tháng. Mỗi vùng ~48×50 km tốn ~125 PU/ảnh S1 và ~155 PU/ảnh S2. Mặc định script tải mọi ảnh S1 trong lũ, mỗi quỹ đạo thêm một ảnh trước lũ, và ảnh S2 của các cặp có |Δt| ≤ 3 ngày.
- **Tham chiếu** = MNDWI(S2 L2A) > 0 trên pixel quang mây (SCL). Đây là **nhãn yếu**: nên báo cáo là "độ phù hợp với tham chiếu quang học", không phải độ chính xác tuyệt đối. Nên kiểm tra bằng mắt một số ô, và nếu có thì đối chiếu với sản phẩm Copernicus EMS.
- **Chỉ số chính** tính trên vùng *không phải nước thường xuyên* (JRC GSW < 90%), vì biển và sông lớn rất dễ nhận ra và làm IoU đẹp giả tạo. Có thêm `recall_new_water` (nước trên vùng JRC < 50%, tức đồng ruộng ngập) và bảng theo lớp ESA WorldCover (`strata.csv`: đất canh tác/lúa, xây dựng, cây gỗ, ...).
- **Theo |Δt|**: lũ miền Trung lên xuống trong vài ngày, mà ảnh S2 trong lũ thường mây 50–85%. Cặp có |Δt| > 3 ngày được báo riêng theo nhóm Δt và không tính vào chỉ số chính.
- **Chỉ số không cần nhãn** (dùng được cả khi S2 toàn mây):
  - `perm_recall` (nước JRC ≥ 90% phải được nhận ra);
  - đất ổn định bị gán nước ở ảnh trước lũ (cận trên của báo động giả);
  - tỉ lệ pixel bất định;
  - diện tích nước mới so với ảnh trước lũ cùng quỹ đạo.
- **Hạn chế đã biết**:
  - Ở ĐBSCL, ruộng lúa đang tưới cũng có nước, nên "báo động giả" ở đó chỉ là cận trên.
  - Đô thị và cây che phủ có tán xạ hai lần (double bounce), nên radar khó thấy nước dưới đó. Xem riêng lớp `xay_dung` / `cay_go`.
  - SCL có thể bỏ sót mây mỏng.

## 6. Giao thức thí nghiệm đề xuất (để trả lời câu hỏi nghiên cứu)

**Câu hỏi nghiên cứu:** điều chỉnh mức học theo chất lượng và Δt có giúp radar học hiệu quả hơn khi ít nhãn, và khi chuyển sang sự kiện lũ mới hay không?

| Thí nghiệm | So sánh | Bằng chứng cần có |
|---|---|---|
| E1. Hiệu quả nhãn | scratch / uniform / full × 10, 25, 100% | đường cong IoU theo % nhãn; khoảng cách lớn nhất ở 10% |
| E2. Tổng quát hoá | test vs **bolivia**; Sen1Floods11 → S1S2-Water test | ΔIoU trên Bolivia, kèm CI95 bootstrap (`compare_runs.py`) |
| E3. Ablation | quality, temporal, full, bỏ biên (`tau_boundary_days=0`), bỏ `lambda_idx`, bỏ `visible_weight` | mỗi thành phần đóng góp gì |
| E4. Mềm vs cứng vs học | hard, adaptive, full, full_adaptive | trọng số vật lý tốt hơn hoặc bổ sung cho cách lọc dựa trên mất mát |
| E5. **Làm hỏng có kiểm soát** | `configs/corruption.yaml`, 0–50% cặp hỏng, uniform vs full | IoU của uniform giảm theo tỉ lệ hỏng, full ổn định hơn; `pair_stats.csv` cho thấy cặp hỏng có trọng số thấp (AUROC) |
| E7. **Zero-shot Việt Nam** | scratch / uniform / full / Otsu trên Quảng Bình, Hà Tĩnh, ĐBSCL | IoU vùng không thường xuyên, recall nước mới, IoU theo lớp phủ và theo Δt, chỉ số không cần nhãn; CI95 bootstrap |
| E6. Độ nhạy | τ_g, τ_b, α, mask_ratio | độ bền của siêu tham số |

Chỉ số: IoU nước (chính), F1, mIoU, IoU trung bình theo sự kiện, và ECE/Brier (vì đầu ra là *bản đồ xác suất*). Chạy ≥3 seed và báo trung bình ± độ lệch chuẩn. Tập test và Bolivia **không** được dùng khi tiền huấn luyện; code sẽ báo lỗi nếu cấu hình đưa chúng vào.

**Phạm vi nhãn:** đánh giá chính là *mặt nước tại thời điểm lũ*. Các cột `flood_excl_permanent_km2` / `new_water_vs_pre_km2` chỉ là **ước lượng minh họa**. Muốn khẳng định khả năng phát hiện vùng ngập mới thì cần ảnh trước lũ và nhãn biến động độc lập.

## 7. Đối chiếu tính mới (cần làm trước khi viết bài)

Danh sách dưới đây được viết từ hiểu biết sẵn có, **chưa được tra cứu lại**. Cần kiểm tra từng mục và bổ sung các công trình 2025–2026:
- Chưng cất quang học → radar cho lũ: *Cross-modal distillation for flood extent mapping*; **TopoDec-KD (2026)** (xung đột giữa hai nguồn ảnh) là công trình gần nhất, cần đọc kỹ.
- Tiền huấn luyện đa phương thức S1–S2: SSL4EO-S12, CROMA (tương phản + MAE), DeCUR, các mô hình nền tảng dùng masked/JEPA đa phương thức (ví dụ AnySat, Galileo).
- Học dự đoán trong không gian biểu diễn: I-JEPA và các biến thể cho viễn thám.
- Tương ứng nhiễu trong học liên phương thức (noisy correspondence, ví dụ NCR) là nền cho baseline `adaptive`.

Điểm khác biệt cần chứng minh: (i) trọng số độ tin cậy **có cơ sở vật lý** (mây, Δt, biên nước) đặt **bên trong mục tiêu dự đoán liên phương thức**, chứ không đặt ở bước chưng cất; (ii) thí nghiệm E4–E5 cho thấy trọng số này giảm việc học sai từ cặp không phù hợp và vượt cả lọc cứng lẫn trọng số học thuần túy.

## 8. Cấu trúc mã

```
configs/        default.yaml, synthetic_smoke.yaml, corruption.yaml, vietnam_events.yaml
ra_cpl/data/    common.py (chuẩn hoá, chất lượng, tăng cường), sen1floods11.py, s1s2water.py,
                synthetic.py, corruption.py
ra_cpl/models/  encoder.py (ResNet nhỏ, GroupNorm), predictor.py (Transformer), unet.py, racpl.py
ra_cpl/         reliability.py, engine.py, losses.py, metrics.py, geo.py, cdse.py (CDSE OData + Sentinel Hub)
scripts/        download_*.py, vn_search_pairs.py, vn_fetch.py, vn_zeroshot.py,
                prepare_s1s2water.py, pretrain.py, finetune.py, evaluate.py, infer.py,
                baseline_otsu.py, compare_runs.py, run_experiments.py
```
