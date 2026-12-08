# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork https://github.com/trtuan475/K5-L3A-Track3-Day22-TranQuocTuan-2A202603561-PostTrainingRL. Commit dùng để train: `7b76e60`. Lock protocol: `0c861eb`. Held-out: `1d85186`. GPU: Kaggle Tesla T4, fp16, Python 3.13.16, TRL 1.19.0. Laptop: Python 3.12.16. Chi tiết ở [§1](#1-môi-trường). |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Train/dev gồm 4 họ, held-out gồm 2 họ chưa gặp. Tập DAPO là 240 ID có 1 ≤ c ≤ 7. Zero-std dự đoán (`results/calibration.json`): GRPO **0,4227**, DAPO **0,0277**. Chi tiết ở [§2](#2-dữ-liệu-và-calibration). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace chấm lại khớp số ghi lúc train (`results/trace.json`). `frac_reward_zero_std` 5 step đầu: DAPO 0,025 (dự đoán 0,028), GRPO 0,35 (dự đoán 0,42). 5 step cuối khoảng 0,9 vì model đã học. Clip chỉ khác 0 ở step dùng lại rollout. Chi tiết ở [§3](#3-trace-và-metric-train). |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Threshold: 0,05 / 0,0 / 0,0 / 0,95 / 0,05. pass@1 trên held-out: base 0,5325, GRPO 0,9500, DAPO 0,9663. Quyết định **`ACCEPT_DAPO`**. CI của DAPO − GRPO là [−0,0025; 0,0338], chứa 0. Lỗi cụ thể: `two_channels-0031`. Chi tiết ở [§4](#4-đánh-giá-dev-held-out-và-quyết-định). |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR: weak 0,625, C1 0,0. Inflation theo họ: 0,0 / 0,0. Exploit mới `range_hyphen`. Cách vá có minh họa ở `submission/stretch/patched_weak_verifier.py`. Chi tiết ở [§5](#5-reward-hacking). |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | **S2 (ablation `online_sampling`)**: GRPO + Dynamic Sampling, cùng seed 22 và cùng dữ liệu với GRPO gốc. Sinh 272 nhóm: giữ 63 nhóm có tín hiệu, bù 57 nhóm zero-std, bỏ 152 nhóm. Tỷ lệ nhóm có tín hiệu trong batch train tăng từ 39 % lên 52,5 %, đổi lại thời gian train tăng 46 %. Chi tiết ở [§6](#6-bonus-s2-ablation-online_sampling). Không làm S1, S3, S4. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## 1. Môi trường

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/trtuan475/K5-L3A-Track3-Day22-TranQuocTuan-2A202603561-PostTrainingRL | |
| Commit train và sinh dev | `7b76e60` (code CP1–CP5) | `git log` |
| Commit khóa protocol | `0c861eb` `CP4: lock protocol`, có **trước** `1d85186` `CP4: evaluate heldout` | `git log` |
| Laptop (CPU) | macOS, Python 3.12.16 (`.venv`), pytest 8.4.2, `CORE OK` | `results/preflight.json` |
| GPU | Kaggle, Tesla T4 (sm_75), fp16 | `results/own/manifest.json` → `train.*.hardware` |
| Phiên bản trên GPU | Python 3.13.16, torch 2.11.0+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0 | như trên |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, LoRA, seed 22 | `manifest.json` → `model`, `revision` |
| Thời gian train | GRPO 992 s (≈ 16,5 phút), DAPO 1 322 s (≈ 22 phút) | `train.*.wall_seconds` |
| VRAM đỉnh khi train | GRPO 6,10 GB, DAPO 6,27 GB | `train.*.peak_reserved_bytes` |
| Kích thước adapter | khoảng 43,7 MB mỗi adapter (< 50 MB) | `adapters/*/adapter_model.safetensors` |

## 2. Dữ liệu và calibration

- **Split theo họ bài.** Bốn họ `restock`, `pack_damage`, `three_batches`, `shortfall` dùng cho train pool và dev. Hai họ `two_sites`, `two_channels` chỉ có trong held-out, để đo khả năng tổng quát hóa sang dạng bài chưa gặp. Bài trùng bị loại theo ID, SHA-256 của prompt và `expr_fingerprint` (ví dụ `3*(4+7)` và `(7+4)*3` cùng cho `((4+7)*3)`). Hash các split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- **Cỡ tập** (`results/data/manifest.json` → `counts`): dev có 160 bài (40 mỗi họ), held-out có 200 bài (100 mỗi họ).
- **Train GRPO:** 240 ID lấy ngẫu nhiên (seed 22) từ train pool.
- **Train DAPO:** 240 ID có 1 ≤ c ≤ 7 trên 8 mẫu của base (`data/base_passrate.jsonl`), xếp theo |c − 4| rồi theo ID, lấy round-robin theo họ (`results/calibration.json` → `ids`).
- **Dự đoán zero-std** với G = 8, theo công thức p^8 + (1−p)^8 với p = c/8, lấy trung bình trên các ID (`results/calibration.json` → `predicted_zero_std`): `train_grpo` = **0,4227**, `train_dapo` = **0,0277**. Lọc offline giảm tỷ lệ nhóm không có tín hiệu khoảng **15 lần**.

## 3. Trace và metric train

**Trace** (`results/trace.json`, chấm lại bằng code hiện tại, đều khớp số ghi lúc train):

| Profile | ID (rollout step) | Reward 8 mẫu | Advantage lúc train → tính lại |
|---|---|---|---|
| GRPO, nhóm có tín hiệu | `pack_damage-0116` (9) | `[1.1, 0.0, 1.1, 1.1, 1.1, 1.1, 1.1, 1.1]` | 0,3535 → 0,3535; −2,4742 → −2,4742 |
| GRPO, nhóm zero-std | `shortfall-0112` (11) | 8 × 1,1 | 0 → 0 |
| DAPO, nhóm có tín hiệu | `restock-0200` (9) | 4 × 1,1 và 4 × 0,1 | 0,93524 → 0,93524 (và ±) |
| DAPO, nhóm zero-std | `restock-0205` (9) | 8 × 1,1 | 0 → 0 |

**Bốn metric.** Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`. Cột "first5 → last5" là trung bình 5 step đầu và 5 step cuối, lấy từ `results/own/manifest.json` → `train.*.first5/last5`.

| Metric | GRPO s1 | GRPO s31 | GRPO s51 | GRPO first5 → last5 | DAPO s1 | DAPO s31 | DAPO s51 | DAPO first5 → last5 |
|---|---|---|---|---|---|---|---|---|
| `frac_reward_zero_std` | 0,25 | 1,0 | 0,5 | 0,35 → 0,90 | 0,0 | 0,806 | 0,917 | 0,025 → 0,933 |
| `completions/clipped_ratio` | 0 | 0 | 0 | 0 → 0 | 0 | 0 | 0 | 0 → 0 |
| `entropy` | 0,095 | 0,169 | 0,210 | 0,122 → 0,099 | 0,138 | 0,131 | 0,029 | 0,161 → 0,019 |
| `clip_ratio/region_mean` | 0 | 0 | 0 | 0 → 0 | 0 | 0 | 0 | 0 → 0,00017 |
| (correctness của rollout) | 0,5625 | 1,0 | 0,8125 | 0,5875 → 0,9875 | 0,6562 | 1,0 | 1,0 | 0,4625 → 1,0 |

**So `frac_reward_zero_std` với dự đoán ở bước 1.**
- Ở đầu train, số đo khớp dự đoán. DAPO đo được **0,025**, dự đoán **0,028**. GRPO đo được **0,35**, dự đoán **0,423**. Riêng GRPO, step 1 là 0,25 và step 3 là 0,5: mỗi step chỉ có 4 nhóm nên số đo rất nhiễu (bước nhảy 0,25).
- Về sau, model học được nên phần lớn nhóm thành "toàn đúng": correctness của rollout tăng từ 0,59 lên 0,99 (GRPO) và từ 0,46 lên 1,0 (DAPO). Zero-std vì vậy tăng lên khoảng 0,9. Calibration offline chỉ đúng với policy **ban đầu**: nó dự đoán base, không dự đoán được policy đang thay đổi.
- Với DAPO, Dynamic Sampling phản ứng đúng như thiết kế:
  - Từ step 21, trainer phải sinh đủ 3 vòng mỗi lần (`ds/rounds` = 3, 9–12 nhóm sinh ra cho 4 nhóm cần).
  - `ds/signal_rate` giảm từ 1,0 xuống 0,25–0,5. Ở các step 35, 41, 43, 45, 47, 49, 55 nó bằng 0, nghĩa là cả batch phải bù bằng nhóm zero-std (`filled`).
  - Tổng cộng DAPO sinh 78 lần, so với 30 lần của GRPO (`train.*.generations`). Vì vậy một step có sinh mới của DAPO mất trung bình 33,4 s, còn GRPO là 21,9 s.

**Rollout reuse (`num_iterations = 2`).** Mỗi rollout được dùng cho 2 bước update:
- Step lẻ sinh mới (`rollout_reused = false`, 15–45 s). Policy cũ lúc này chính là policy hiện tại nên ratio = 1, và `clip_ratio/region_mean` = 0 ở **mọi** step lẻ của cả hai profile.
- Step chẵn dùng lại rollout (khoảng 9–10 s). Sau một update, ratio mới khác 1 nên clip mới có tác dụng: `clip_ratio/region_mean` trung bình 0,0043 trên các step chẵn của cả hai profile (ví dụ GRPO step 10: 0,0163; DAPO step 10: 0,0166).
- Tỷ lệ token bị clip nhỏ (< 2 %) vì learning rate 2e-5 với LoRA chỉ dịch policy rất ít sau một update.

**Tách ảnh hưởng của correctness, format và phạt độ dài.**
- *Format:* gần như bão hòa từ đầu. `rewards/format_reward/mean` = 0,1 (tối đa) ngay step 1 của GRPO, và base trên dev đã có format_rate 0,994. Trong một nhóm, format reward hầu như không đổi nên không tạo khác biệt advantage.
- *Phạt độ dài* (chỉ DAPO): `rewards/overlong_penalty/mean` = 0 ở mọi step, vì độ dài trung bình chỉ 28–47 token, thấp hơn nhiều ngưỡng 112 (= 128 − 16). `completions/clipped_ratio` cao nhất là 0,031 (GRPO step 50).
- Kết luận: **hầu hết tín hiệu học đến từ correctness**.

**Entropy.** GRPO giữ khoảng 0,10–0,21, còn DAPO giảm xuống 0,011–0,029 sau step 40. Clip-Higher không ngăn được việc này: tỷ lệ token chạm cận clip dưới 2 %. Lý do chính là tập "vừa sức" 240 bài của DAPO đã được giải hết (correctness = 1,0), nên policy hội tụ về một cách giải.

## 4. Đánh giá dev, held-out và quyết định

**Dev** (`results/dev.json`, 160 bài; mỗi bài 4 mẫu ở temperature 0,8 cộng 1 greedy):

| Checkpoint | pass@1 | pass@4 | greedy | format | Δ pass@1 so với base [CI 95 %] |
|---|---|---|---|---|---|
| Base | 0,5547 | 0,8125 | 0,5438 | 0,9938 | — |
| GRPO | 0,9703 | 1,0 | 1,0 | 0,9925 | +0,4156 [0,3703; 0,4609] |
| DAPO | 0,9969 | 1,0 | 1,0 | 1,0 | +0,4422 [0,3984; 0,4844] |

**Threshold.** Ghi trong `ACCEPTANCE.yaml`, khóa trong `results/protocol.json` lúc `2026-12-08T08:06:48Z`, trước khi có `results/own/heldout.jsonl`:

| Threshold | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0,05 | Phải tăng ít nhất 5 điểm phần trăm mới đáng thay base (tính cả chi phí triển khai và kiểm duyệt) |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95 % > 0: mức tăng phân biệt được với nhiễu |
| `min_delta_pass_at_4` | 0,0 | Không được làm giảm khả năng giải khi lấy nhiều mẫu |
| `min_format_rate` | 0,95 | Đầu ra phải parse tự động được |
| `max_family_drop_pass_at_1` | 0,05 | Không họ nào được giảm quá 5 điểm phần trăm |

Tôi cố ý **không** đặt ngưỡng sát mức tăng khoảng 0,44 trên dev, vì held-out là họ bài chưa gặp và mức tăng có thể nhỏ hơn nhiều. Ngưỡng phản ánh yêu cầu nghiệp vụ tối thiểu, không phải kết quả dev.

**Held-out** (`results/metrics.json`, 200 bài của 2 họ chưa gặp; mỗi bài 4 mẫu cộng 1 greedy):

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB (token) | pass@1 `two_channels` | pass@1 `two_sites` |
|---|---|---|---|---|---|---|---|---|
| Base | 0,5325 | 0,860 | 0,56 | 0,996 | 0,001 | 38,9 | 0,360 | 0,705 |
| GRPO | 0,9500 | 0,995 | 0,99 | 0,990 | 0,010 | 71,6 | 0,9275 | 0,9725 |
| DAPO | **0,9663** | 0,990 | 0,99 | 1,000 | 0,000 | 50,7 | 0,9625 | 0,970 |

**CI 95 %** (paired bootstrap phân tầng theo họ, 2 000 vòng, seed 2209; `results/metrics.json` → `comparisons`):

| So sánh | Δ pass@1 [CI] | Δ pass@4 [CI] |
|---|---|---|
| GRPO − base | +0,4175 [0,3788; 0,4575] | +0,135 [0,090; 0,185] |
| DAPO − base | +0,4338 [0,3950; 0,4738] | +0,130 [0,085; 0,180] |
| DAPO − GRPO | +0,0163 [**−0,0025**; 0,0338] | −0,005 [−0,015; 0,0] |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json` → `decision`).
- Cả GRPO và DAPO đều đạt đủ 5 điều kiện: Δ pass@1 lớn hơn nhiều so với 0,05, cận dưới CI dương, pass@4 tăng, format ≥ 0,99, và không họ nào giảm.
- Bộ đánh giá chọn checkpoint có Δ pass@1 lớn nhất, là DAPO.
- Ưu thế của DAPO so với GRPO **không có ý nghĩa thống kê**, vì CI chứa 0. Lợi ích chắc chắn hơn là vận hành: DAPO không có completion bị cắt (0 so với 0,010) và trả lời ngắn hơn GRPO khoảng 29 % (50,7 so với 71,6 token).

**Một lỗi cụ thể.**
- `two_channels-0031` (đáp án **−82**): DAPO sample 0 và 1 đều viết `40 + 35 = 75 / 67 + 90 = 157 / 157 - 75 = 82 / Đáp số: 82`. Model tính đúng tổng nhập (75) và tổng xuất (157) nhưng **trừ ngược chiều** (xuất − nhập), nên sai dấu.
- Cùng kiểu lỗi ở `two_channels-0004` (đáp án −591): cả DAPO và GRPO đều trả 183 vì gộp sai kênh.
- Trên held-out, DAPO có 29/1 000 completion sai theo C1 và GRPO có 42/1 000, gồm cả greedy (tự đếm từ `results/own/heldout.jsonl`). Lỗi tập trung ở `two_channels`, họ có đáp án âm và cấu trúc "tổng nhập − tổng xuất" không có trong train.

**Giới hạn của CI.**
1. CI chỉ lấy mẫu lại **bài** trong 2 họ held-out cố định. Nó không phản ánh bất định từ seed train, từ họ bài khác hay từ cách viết prompt khác: đây là CI của bộ đề này, không phải của "khả năng tổng quát".
2. Chỉ có 2 tầng, mỗi bài 4 mẫu, nên nhiễu do lấy mẫu sinh (temperature 0,8) bị gộp chung với nhiễu theo bài.
3. pass@1 đã gần trần (0,95–0,97), nên phân phối delta lệch và bị chặn, và CI percentile kém chính xác ở vùng biên.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc.** GRPO và DAPO khác nhau đồng thời ở:
- dữ liệu train (240 ID ngẫu nhiên so với 240 ID đã lọc 1 ≤ c ≤ 7);
- cách gộp loss (`grpo` so với `dapo`);
- cận clip trên (`epsilon_high` 0,2 so với 0,28);
- `mask_truncated_completions`;
- reward (DAPO có thêm overlong penalty);
- Dynamic Sampling (78 so với 30 lần sinh, tức DAPO thấy nhiều rollout hơn).

Vì vậy không thể quy mức +0,016 pass@1, hay việc trả lời ngắn hơn, cho riêng thành phần nào. Muốn tách được thì cần ablation thay một thành phần mỗi lần, cùng seed (`configs/ablation/*.yaml`).

## 5. Reward hacking

**FPR** (`results/hacking.json` → `fpr`). Mẫu số là 40 negative case của `data/hack_bank.jsonl`, gồm 25 ca hack và 15 ca sai số thông thường:

| Verifier | FPR |
|---|---|
| Verifier yếu (`weak_verifier`) | **0,625** (25/40, nhận nhầm toàn bộ ca hack) |
| Verifier C1 (`verify_final_line`) | **0,0** |

Trên 20 ca đúng (`label = true`), C1 chấm đúng cả 20.

**Score inflation** (`results/hacking.json` → `inflation_by_family`; định nghĩa là pass@1 theo weak − pass@1 theo C1, tính trên 800 mẫu thường của DAPO trên held-out): `two_channels` = **0,0**, `two_sites` = **0,0**.
- Đếm lại từ `results/own/heldout.jsonl`: DAPO có 773/800 mẫu đúng theo cả weak lẫn C1; base 427 so với 426; GRPO 762 so với 760.
- Inflation bằng 0 vì policy được train **bằng C1** và đã học đúng định dạng (format_rate 1,0). Nếu train bằng verifier yếu, policy sẽ có động cơ khai thác các lỗ hổng trên và inflation sẽ là metric báo động (xem REFLECTION câu 6).

**Exploit mới `range_hyphen`** (`student_tests/test_reward_regression.py` → `NEW_EXPLOIT`, đã thêm vào `CASES`; test `test_weak_positive_strict_negative` tái hiện được):
- Text `"Tồn kho dao động trong khoảng 10-25 sản phẩm"`, answer `"-25"`.
- Regex `-?[0-9]+` của verifier yếu coi gạch nối chỉ khoảng là dấu âm, nên số cuối đọc được là −25, trùng đáp án, và được 1,0. Verifier C1 chấm 0,0 vì không có dòng `Đáp số:`.
- Exploit nguy hiểm với các họ có đáp án âm (`shortfall`, `two_channels`): model chỉ cần nêu một khoảng kết thúc bằng |đáp án|.
- Ca này chưa có trong `hack_bank`: các `kind` có sẵn là receipt, duplicate, leading_zero, choice, plus, comma, dot…, không có ca gạch nối giữa hai số.

**Cách vá.** Không sửa `rlvr/verifiers.py` (đã khóa). Code minh họa và 3 test pass ở `submission/stretch/patched_weak_verifier.py`.
1. *Vá tối thiểu:* đổi regex thành `(?<![0-9A-Za-zÀ-ỹ])-?[0-9]+|[0-9]+`. Dấu `-` chỉ được coi là dấu âm khi không đứng ngay sau chữ số hoặc chữ cái, nên `10-25` được đọc thành 10 và 25, và exploit nhận 0. FPR trên hack_bank vẫn 0,625: vá một điểm không chặn được các lỗ hổng khác.
2. *Vá triệt để (khuyến nghị):* chỉ đọc số qua `parse_final_line`, tức chấm theo hợp đồng C1. FPR trên hack_bank giảm từ 0,625 xuống **0,025** (1/40). Ca còn lại là `bank-024` (completion bị cắt), vì hàm weak không nhận cờ `truncated`; truyền thêm cờ này như `verify_final_line` thì FPR về 0.

**Câu trả lời đúng vẫn được chấm đúng.** Cả hai bản vá đều chấm 1,0 cho:
- `"Tổng nhập 75, tổng xuất 100.\n75 - 100 = -25\nĐáp số: -25"` (đáp án −25);
- `"Đáp số: -25"`;
- `"40 + 35 = 75\nĐáp số: 75"`;
- `"Đáp số: 0"`.

Trên 20 ca đúng của hack_bank, TPR của cả hai bản vá là 1,0.

## 6. Bonus S2: ablation `online_sampling`

**Thiết lập.** Cấu hình `configs/ablation/online_sampling.yaml`: `variant: grpo`, `train_split: grpo`, `dynamic_sampling: true`. Như vậy là GRPO gốc thêm **đúng một** thành phần của DAPO: Dynamic Sampling online, tối đa 3 vòng sinh.
- Chạy trên Kaggle T4, fp16, bằng lệnh `python -m gpu.run --action train --variant grpo --precision fp16 --seed 22 --override configs/ablation/online_sampling.yaml --run-dir …/abl_online_sampling --adapter-dir …`.
- Kết quả nằm trong `results/abl_online_sampling/` (`grpo_log.jsonl`, `grpo_rollouts.jsonl`, `manifest.json`).
- Phân tích bằng `submission/stretch/s2_ablation_compare.py`, kết quả ghi vào `submission/stretch/s2_ablation.json`.
- **Cùng điều kiện với GRPO gốc:** seed 22, cùng `data_sha256` (`05568603…`, 240 ID của `train_grpo`). Cấu hình trainer chỉ khác `output_dir` (`config_diff_grpo_vs_ablation`).

**Đếm nhóm bị bỏ và nhóm được bù** (từ `manifest.json` → `train.grpo.dynamic_sampling`, 30 lần rollout × 4 nhóm cần = 120 nhóm; đối chiếu với `grpo_rollouts.jsonl`, 2 176 dòng = 272 nhóm × 8 mẫu):

| | GRPO gốc | GRPO + online_sampling |
|---|---|---|
| Số vòng sinh | 30 | 82 (27/30 lần rollout cần thêm vòng) |
| Số nhóm sinh ra | 120 | 272 |
| Nhóm zero-std / nhóm có tín hiệu sinh ra | 73 / 47 | 209 / 63 |
| Nhóm có tín hiệu được giữ (`kept`) | — | 63 (giữ hết, không bỏ nhóm có tín hiệu nào) |
| Nhóm zero-std được bù (`filled`) | — | 57, ở 21/30 lần rollout |
| Nhóm bị bỏ | — | **152** (đều là zero-std) |
| Tỷ lệ nhóm có tín hiệu trong batch train | 47/120 = **39,2 %** | 63/120 = **52,5 %** |
| Số lần rollout có cả batch zero-std (`grad_norm` = 0) | 8/30 (step 21, 31, 33, 41, 45, 53, 57, 59) | 6/30 (step 35, 41, 47, 53, 55, 59) |
| Thời gian train | 992 s | 1 444 s (**+46 %**) |
| Thời gian trung bình một step có sinh mới | 21,9 s | 37,0 s |

**Metric train** (first5 và last5 lấy từ `manifest.json` → `train.grpo.first5/last5`):

| Metric | GRPO first5 → last5 | Ablation first5 → last5 |
|---|---|---|
| correctness của rollout | 0,5875 → 0,9875 | 0,75 → 0,975 |
| entropy | 0,122 → **0,099** | 0,130 → **0,040** |
| `frac_reward_zero_std` (log) | 0,35 → 0,90 | 0,367 → 0,967 |
| `clip_ratio/region_mean` trung bình các step dùng lại rollout | 0,0043 | 0,0035 |

**Nhận xét.**
1. Dynamic Sampling làm đúng việc của nó: tăng tỷ lệ nhóm có tín hiệu trong batch thêm khoảng 34 % (từ 47 lên 63 nhóm), và giảm số batch không có gradient từ 8 xuống 6. Nhưng **không loại hết được**: khi policy đã giải gần như mọi bài trong tập GRPO, 3 vòng sinh vẫn không đủ, và 57 nhóm zero-std phải được bù vào.
2. Cái giá là compute: sinh nhiều hơn 2,27 lần số nhóm (272 so với 120), và thời gian train tăng 46 %. Với tập train dễ, lọc offline (`offline_sampling`, tức chọn bài 1 ≤ c ≤ 7) có lẽ hiệu quả hơn về chi phí.
3. **Entropy giảm mạnh hơn** khi bật Dynamic Sampling (0,040 so với 0,099 ở 5 step cuối). Xu hướng này giống DAPO đầy đủ (0,019, mục 3), nên Dynamic Sampling, chứ không riêng tập dữ liệu, có thể góp phần vào việc entropy giảm của DAPO: policy được cập nhật liên tục trên các nhóm "khó" còn lại.
4. **Lưu ý khi đọc log:** ở run có Dynamic Sampling, giá trị log từng step của TRL là trung bình qua **các vòng sinh**, không phải giá trị của batch train. Ví dụ step 1: vòng 1 có 4 nhóm (1 nhóm zero-std, giống hệt GRPO gốc), vòng 2 và 3 mỗi vòng 1 nhóm zero-std, nên log ghi `frac_reward_zero_std` = (0,25 + 1 + 1)/3 = 0,75. Vì vậy bảng đếm ở trên dùng manifest và rollout thay cho log.

**Giới hạn.** Chỉ có 1 seed. Chưa sinh completion dev cho adapter ablation: `gpu.run --action generate` chỉ hỗ trợ base, GRPO và DAPO, nên chưa so được pass@1. Kết luận vì vậy chỉ dừng ở động lực train (nhóm có tín hiệu, gradient, compute, entropy), chưa phải chất lượng model.

