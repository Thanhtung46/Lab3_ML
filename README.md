# Lab 03 – Tái lập RRG-Mamba (Sinh báo cáo X-quang với Mô hình Không gian Trạng thái)

Mã nguồn tái lập và đánh giá thực nghiệm cho bài báo:

> **RRG-Mamba: Efficient Radiology Report Generation with State Space Model**  
> Xiaodi Hou, Xiaobo Li, Mingyu Lu, Simiao Wang, Yijia Zhang — *IJCAI-2025* (CORE A\*)  
> Mã nguồn gốc: <https://github.com/Eleanorhxd/RRG-Mamba>

---

## 1. Phân biệt phần dùng lại và phần nhóm tự cài đặt / khôi phục

Do repo gốc của tác giả thiếu nhiều module nền và **không công khai mã nguồn GDLM / SS2D / mambaIR**, nhóm đã thực hiện khôi phục và cài đặt lại theo các phương trình (6)–(12) của bài báo:

| Thành phần | Nguồn gốc | Ghi chú |
|---|---|---|
| Khung huấn luyện `main.py`, `modules/` lõi, `files/iu_xray/` | Dùng lại từ repo gốc `RRG-Mamba` (kế thừa `R2Gen` & `CAMANet`) | Giữ nguyên bản sao lưu `*.orig` cho các file đã vá |
| 9 module phụ (`ContraNorm.py`, `Bi_direct_adapter.py`, `forebacklearning.py`, `standard_trans.py`, `metrics.py`, `loss.py`, ...), `swintrans/`, `vit/`, `configs/`, `pycocoevalcap/` | Khôi phục từ `R2Gen` / `CAMANet` / `pycocoevalcap` | Bổ sung `meteor/data/paraphrase-en.gz` để tính METEOR |
| `RRG-Mamba/models/ss2d.py`, `models/gdlm.py`, `models/mambair.py` | **Nhóm tự cài đặt lại** | SS2D 4 hướng + RoPE 2D, DPB + Conv + SS2D (GDLM), RSSB |
| Vá `models/model.py`, `modules/utils.py`, `modules/visual_extractor.py` | **Nhóm chỉnh sửa** | Sửa lỗi nối `gbl_feats` không nhận gradient → dùng `--gdlm_fusion concat` (`d_vf`: 1024 → 2048); bổ sung cờ `--use_gdlm`, `--gdlm_input`, `--gdlm_fusion`, `--gdlm_no_rope` |
| `scripts/` & `ML_HCMUS.ipynb` | **Nhóm tự xây dựng** | Tự động hóa kiểm tra môi trường, biên dịch wheel L4, hàng đợi train/resume có `LOCK`, đánh giá toàn tập test, vẽ biểu đồ & phân tích lỗi |

---

## 2. Cấu trúc thư mục

```text
Lab3/
├── ML_HCMUS.ipynb               # Notebook chính chạy trên Google Colab (T4 / L4)
├── ML_HCMUS_archive.ipynb       # Bản lưu lịch sử thử nghiệm cũ (chỉ để tham khảo)
├── requirements_colab.txt       # Danh sách thư viện đầy đủ (pip freeze trên Colab)
├── scripts/                     # Các module tiện ích cho notebook
│   ├── __init__.py              # Đường dẫn chuẩn & helper chung
│   ├── env_check.py             # Kiểm tra GPU, wheel Mamba, MD5, dữ liệu, Java/METEOR, smoke test
│   ├── train_manager.py         # Hàng đợi train nền, LOCK chống chạy đè, auto-resume, monitor
│   ├── eval_utils.py            # Đánh giá toàn tập test, xuất CSV/JSON, vẽ biểu đồ, phân tích lỗi
│   ├── demo_utils.py            # Giải phóng VRAM & demo sinh báo cáo trên ảnh X-quang
│   └── build_l4.py              # Biên dịch wheel causal-conv1d & mamba-ssm cho GPU L4 (sm_89)
└── RRG-Mamba/                   # Mã nguồn mô hình đã khôi phục & vá đầy đủ
    ├── main.py
    ├── config_swin.py
    ├── configs/
    ├── models/                  # model.py (+ .orig), gdlm.py, ss2d.py, mambair.py, classifier.py
    ├── modules/                 # utils.py (+ .orig), visual_extractor.py (+ .orig), trainer.py, ...
    ├── pycocoevalcap/           # BLEU, METEOR (+ paraphrase-en.gz), ROUGE, CIDEr
    ├── swintrans/
    ├── vit/
    └── files/iu_xray/           # annotation.json, labels.json
```

---

## 3. Môi trường tính toán & Thư viện phụ thuộc

- **Phần cứng:** Google Colab **NVIDIA L4 (`sm_89`, 24 GB VRAM)** hoặc **NVIDIA T4 (`sm_75`, 16 GB VRAM)**.
- **Phần mềm:** Python `3.13`, PyTorch `2.14.1+cu130`, CUDA `13.0`, Java Runtime (bắt buộc cho `METEOR`).
- **Thư viện chính:** `mamba-ssm==2.3.2.post1`, `causal-conv1d==1.7.0`, `einops`, `timm`, `yacs`, `torchcam`, `ml_collections`, `opencv-python`, `pandas`, `scipy` (chi tiết trong `requirements_colab.txt`).
- **Ghi chú biên dịch Mamba trên Colab:** Khi tự build wheel cho L4/T4 (`scripts/build_l4.py`), `setup.py` của `causal-conv1d` và `mamba-ssm` được vá 2 điểm: (1) chỉ giữ kiến trúc GPU đích (`sm_89` hoặc `sm_75`) để rút ngắn thời gian biên dịch ~9 lần; (2) đổi chuẩn C++ từ `-std=c++17` sang `-std=c++20` để tương thích với PyTorch 2.14+.

---

## 4. Dữ liệu & Quy tắc chia tập (IU X-Ray)

- **Nguồn dữ liệu:** Indiana University Chest X-Ray (`IU X-Ray`), đặt file nén tại `MyDrive/Lab03_RRG_Mamba/data/iu_xray.zip` (tự động giải nén vào `/content/data/iu_xray/` khi chạy `check_all()`).
- **Cấu trúc trên Google Drive (`MyDrive/Lab03_RRG_Mamba/`):**
  ```text
  Lab03_RRG_Mamba/
  ├── ML_HCMUS.ipynb
  ├── requirements_colab.txt
  ├── scripts/
  ├── RRG-Mamba/
  ├── data/iu_xray.zip
  ├── wheels/         # Wheel Mamba cho T4 (sm_75)
  ├── wheels_l4/      # Wheel Mamba cho L4 (sm_89)
  └── runs/           # Checkpoint, log và kết quả eval
  ```
- **Chia tập Train / Val / Test** trong `RRG-Mamba/files/iu_xray/annotation.json` (chuẩn R2Gen, tách biệt theo bệnh nhân để tránh data leakage, mỗi ca gồm cặp 2 ảnh thẳng + nghiêng):
  - **Train:** `2,069` báo cáo (`4,138` ảnh — 70.0%)
  - **Val:** `296` báo cáo (`592` ảnh — 10.0%)
  - **Test:** `590` báo cáo (`1,180` ảnh — 20.0%)
  - *(Lưu ý: `RRG-Mamba/README.md` của tác giả ghi bảng thống kê gốc 3,955 ca IU X-Ray, nhưng file `annotation.json` thực tế đính kèm trong repo là bản chuẩn R2Gen 2,955 ca sau khi lọc bỏ các ca thiếu Findings hoặc thiếu cặp 2 ảnh.)*

---

## 5. Siêu tham số huấn luyện & Random Seed

Cấu hình đồng nhất cho cả 2 bản thực nghiệm (`iu_full_gdlm` và `iu_wo_gdlm`), kế thừa từ `RRG-Mamba/run_iu.sh`:

| Tham số | Giá trị | Tham số | Giá trị |
|---|---|---|---|
| `ve_name` | `densenet121` | `ed_name` | `r2gen` |
| `batch_size` | `32` | `epochs` / `early_stop` | `100` / `50` |
| `optim` | `Adam` | `weight_decay` | `5e-5` |
| `lr_ve` / `lr_ed` | `1e-3` / `2e-3` | `lr_scheduler` / `decay_rate` | `step` (50 ep) / `0.8` |
| `max_seq_length` | `60` | `threshold` (vocab) | `3` |
| `seed` | `9233` | `topk` / `mse_w` / `cls_w` | `0.25` / `0.15` / `1` |
| `gdlm_input` / `gdlm_size` | `feature` / `base` | `gdlm_fusion` | `concat` (chỉ bật ở `iu_full_gdlm`) |

Checkpoint tốt nhất (`model_best.pth`) được chọn nghiêm ngặt theo **tập validation** (không chọn theo tập test).

---

## 6. Hướng dẫn chạy

### Cách 1: Chạy trên Google Colab bằng `ML_HCMUS.ipynb` (Khuyến nghị)

1. Upload thư mục `scripts/`, `RRG-Mamba/`, `requirements_colab.txt` và `ML_HCMUS.ipynb` vào `MyDrive/Lab03_RRG_Mamba/`.
2. Mở `ML_HCMUS.ipynb` bằng Google Colab → chọn **Runtime → Change runtime type → L4 GPU** (hoặc **T4 GPU**).
3. Chạy theo nhu cầu:
   - **Khởi tạo đầu phiên (bắt buộc):** Chạy **Ô 0** *(Mount Drive & nạp `scripts/`)* → **Ô 1.1** (`check_all()`).
   - **Đánh giá toàn tập Test & Xuất biểu đồ (khi đã có checkpoint):** Chạy **2 ô ở Mục 2.3** (`evaluate_test`, `export_error_cases`, `compare_experiments`, `plot_training_curves`). Kết quả lưu tại `runs/<bản>/eval/` và `runs/training_curves.png`, `runs/comparison_summary.csv`.
   - **Chạy Demo sinh báo cáo:** Chạy **Ô 3.2** (`run_demo()`). Có thể truyền cặp 2 ảnh X-quang riêng qua `MY_IMAGES = ('anh_thang.png', 'anh_nghieng.png')`.
   - **Huấn luyện mới / Resume:** Sửa `NGUOI_CHAY`, `CHAY_BAN` rồi chạy **Ô 2.1** (`start_train()`); theo dõi bằng **Ô 2.2** (`monitor_train()`).
   - **Biên dịch lại wheel L4** *(chỉ cần khi chưa có 2 file `.whl` trong `wheels_l4/`)*: đổi `RUN_BUILD_L4 = True` ở **Mục 4.1–4.2**.

### Cách 2: Chạy trực tiếp bằng dòng lệnh (CLI)

Từ bên trong thư mục `RRG-Mamba/`:

```bash
# 1. Huấn luyện bản đầy đủ có GDLM (iu_full_gdlm)
python main.py --exp_name iu_full_gdlm \
  --data_dir /content/data --label_path labels.json --dataset_name iu_xray \
  --max_seq_length 60 --threshold 3 --batch_size 32 --num_workers 2 --epochs 100 \
  --lr_ve 1e-3 --lr_ed 2e-3 --ve_name densenet121 --ed_name r2gen \
  --cfg ./configs/swin_tiny_patch4_window7_224.yaml --early_stop 50 \
  --weight_decay 5e-5 --optim Adam --decay_epochs 50 --warmup_epochs 0 \
  --warmup_lr 1e-4 --lr_scheduler step --decay_rate 0.8 --seed 9233 \
  --addcls --cls_w 1 --fbl --attn_cam --attn_method max --topk 0.25 --layer_id 2 --mse_w 0.15 \
  --use_gdlm --gdlm_input feature --gdlm_size base --gdlm_fusion concat

# 2. Huấn luyện bản loại bỏ GDLM (iu_wo_gdlm) — bỏ các cờ --use_gdlm ...
python main.py --exp_name iu_wo_gdlm \
  --data_dir /content/data --label_path labels.json --dataset_name iu_xray \
  --max_seq_length 60 --threshold 3 --batch_size 32 --num_workers 2 --epochs 100 \
  --lr_ve 1e-3 --lr_ed 2e-3 --ve_name densenet121 --ed_name r2gen \
  --cfg ./configs/swin_tiny_patch4_window7_224.yaml --early_stop 50 \
  --weight_decay 5e-5 --optim Adam --decay_epochs 50 --warmup_epochs 0 \
  --warmup_lr 1e-4 --lr_scheduler step --decay_rate 0.8 --seed 9233 \
  --addcls --cls_w 1 --fbl --attn_cam --attn_method max --topk 0.25 --layer_id 2 --mse_w 0.15
```

---

## 7. Kết quả tái lập trên tập Test IU X-Ray (590 mẫu)

Đánh giá bằng `scripts/eval_utils.py` từ `model_best.pth` (chọn theo tập validation):

| Mô hình | Best Epoch | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Thời gian eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iu_wo_gdlm` (không GDLM) | 25 | 0.4777 | 0.3099 | 0.2173 | 0.1614 | **0.2170** | 0.3846 | 0.2990 | 115.2s |
| **`iu_full_gdlm` (có GDLM)** | 30 | **0.4939** | **0.3333** | **0.2481** | **0.1903** | 0.2118 | **0.3901** | **0.3825** | 117.0s |
| **Chênh lệch (`full - wo`)** | — | **+0.0162** | **+0.0234** | **+0.0308** | **+0.0289** | -0.0052 | **+0.0055** | **+0.0835** | +1.8s (+1.56%) |
| *Bài báo gốc — RRG-Mamba* | *16* | *0.528* | *0.368* | *0.271* | *0.207* | *0.215* | *0.408* | — | — |

- Việc tích hợp khối **GDLM** do nhóm tự cài đặt giúp cải thiện rõ rệt hầu hết các độ đo (`BLEU-4 +2.89%`, `CIDEr +8.35%`) trong khi chi phí suy luận gần như không đổi (`+1.56%`).
- Kết quả `iu_full_gdlm` (`BLEU-4 = 0.1903`) vượt qua các phương pháp đối chứng trong Bảng 1 của bài báo như R2Gen (`0.165`), R2GenCMN (`0.170`), MAN (`0.170`), METransformer (`0.172`) và R2Gen-Mamba (`0.176`).

---

## 8. Trích dẫn & Ghi nhận nguồn

- **RRG-Mamba:** X. Hou et al., *"RRG-Mamba: Efficient Radiology Report Generation with State Space Model"*, IJCAI-2025.
- **R2Gen:** Z. Chen et al., *"Generating Radiology Reports via Memory-driven Transformer"*, EMNLP 2020.
- **CAMANet:** J. Wang et al., *"CAMANet: Class Activation Map Guided Attention Network for Radiology Report Generation"*, IEEE JBHI 2024.
