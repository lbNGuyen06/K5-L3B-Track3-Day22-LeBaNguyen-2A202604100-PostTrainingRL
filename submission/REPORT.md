# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Kaggle, Tesla T4 (sm_75), fp16; Python 3.13.16, TRL 1.19.0 trên GPU; laptop Python 3.12.13. Chi tiết ở [mục 1](#1-môi-trường). |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID train mỗi profile; dự đoán zero-std GRPO 0,423, DAPO 0,028. Chi tiết ở [mục 2](#2-dữ-liệu-và-calibration). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Bảng 4 metric tại step 1, 8, 30/31, 60; 5 step đầu khớp dự đoán; clip chỉ khác 0 ở step reuse. Chi tiết ở [mục 3](#3-trace-và-4-metric-train). |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Quyết định held-out `ACCEPT_DAPO`; DAPO − GRPO CI chứa 0. Chi tiết ở [mục 4](#4-đánh-giá-dev-và-held-out). |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR weak 0,625, strict 0,0; inflation 0,0; exploit gạch nối thành dấu âm. Chi tiết ở [mục 5](#5-reward-hacking). |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Không làm bonus. |

Mọi số liệu dưới đây được tính từ các tệp đã commit trong repo; mỗi bảng ghi rõ tệp nguồn, đơn vị và mẫu số.

## 1. Môi trường

| Mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/lbNGuyen06/K5-L3B-Track3-Day22-LeBaNguyen-2A202604100-PostTrainingRL | `git remote` |
| Commit code dùng để train | `4c2ce40` (CP3: profiles and dynamic sampling) | `git log` |
| Commit khóa protocol | `cef2a7a` (CP4: lock protocol) | `git log`, `results/protocol.json` |
| Commit đánh giá held-out | `7d9aa94` (CP4: evaluate heldout) | `git log` |
| GPU | Kaggle, Tesla T4 (sm_75), fp16 | `results/own/manifest.json` → `train.*.hardware` |
| Model | `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc` | `results/own/manifest.json` |
| Python / thư viện trên GPU | Python 3.13.16; trl 1.19.0, transformers 5.24.1, torch 2.11.0+cu130, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0 | `results/own/manifest.json` |
| Python trên laptop | 3.12.13 (pytest 8.4.2) | `results/preflight.json` |
| Thời gian train | GRPO 933 s, DAPO 1285 s (60 step mỗi profile) | `manifest.json` → `train.*.wall_seconds` |
| Bộ nhớ đỉnh khi train | GRPO 6,10 GB, DAPO 6,27 GB | `manifest.json` → `peak_reserved_bytes` |
| Seed | data 22, train 22, decoding 2222, bootstrap 2209 | `calibration.json`, `manifest.json`, `metrics.json` |

## 2. Dữ liệu và calibration

Nguồn: `results/data/*.jsonl`, `results/calibration.json`.

| Split | Số bài | Họ bài |
|---|---:|---|
| `train_grpo` | 240 | 4 họ train: `pack_damage`, `restock`, `shortfall`, `three_batches` |
| `train_dapo` | 240 | cùng 4 họ, chỉ giữ bài có 1 ≤ c ≤ 7 trên 8 lần thử của base (`data/base_passrate.jsonl`) |
| `dev` | 160 | cùng 4 họ train |
| `heldout` | 200 | 2 họ chưa gặp: `two_channels`, `two_sites` |

Dự đoán tỷ lệ nhóm zero-std với G = 8 (`calibration.json` → `predicted_zero_std`):

- `train_grpo`: **0,4227**
- `train_dapo`: **0,0277**

Lọc theo pass rate làm tỷ lệ zero-std dự đoán giảm khoảng 15 lần, vì chỉ giữ những bài mà base vừa làm được vừa làm sai.

## 3. Trace và 4 metric train

### Trace

Nguồn: `results/trace.json`. Reward và advantage tính lại từ code khớp với số ghi lúc train.

| Profile | ID | Step | Reward 8 completion | Advantage |
|---|---|---:|---|---|
| GRPO | `pack_damage-0116` | 9 | 7 × 1,1 và 1 × 0,0 | 7 × +0,353, 1 × −2,474 |
| GRPO | `shortfall-0112` | 11 | 8 × 1,1 (zero-std) | tất cả 0 |
| DAPO | `restock-0200` | 9 | 4 × 1,1 và 4 × 0,1 | ±0,935 |
| DAPO | `restock-0205` | 9 | 8 × 1,1 (zero-std) | tất cả 0 |

Ở `pack_damage-0116`, completion sai duy nhất nhận advantage −2,474. Đó là phạt lớn vì nó hiếm trong nhóm. Ở nhóm zero-std, advantage bằng 0 nên nhóm đó không đóng góp gradient.

### 4 metric tại các step

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`. Mỗi rollout step có 4 prompt × G = 8, tức 32 completion.

| Profile | Step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness |
|---|---:|---:|---:|---:|---:|---:|
| GRPO | 1 (mới) | 0,25 | 0,000 | 0,095 | 0,0000 | 0,563 |
| GRPO | 8 (reuse) | 0,00 | 0,000 | 0,174 | **0,0412** | 0,531 |
| GRPO | 31 (mới) | 1,00 | 0,000 | 0,158 | 0,0000 | 1,000 |
| GRPO | 60 (reuse) | 1,00 | 0,000 | 0,061 | 0,0000 | 1,000 |
| DAPO | 1 (mới) | 0,00 | 0,000 | 0,138 | 0,0000 | 0,656 |
| DAPO | 8 (reuse) | 0,00 | 0,000 | 0,111 | 0,0000 | 0,875 |
| DAPO | 31 (mới) | 0,92 | 0,000 | 0,060 | 0,0000 | 1,000 |
| DAPO | 60 (reuse) | 1,00 | 0,000 | **0,005** | 0,0000 | 1,000 |

Tổng hợp trên 60 step:

| Metric | GRPO trung bình / lớn nhất | DAPO trung bình / lớn nhất |
|---|---|---|
| `frac_reward_zero_std` | 0,642 / 1,00 | 0,675 / 1,00 |
| `completions/clipped_ratio` | 0,0031 / 0,0312 (step 15) | 0,0000 / 0,0000 |
| `entropy` | 0,109 / 0,201 | 0,066 / 0,182 |
| `clip_ratio/region_mean` | 0,0021 / 0,0412 (step 8) | 0,0021 / 0,0651 (step 6) |

### So `frac_reward_zero_std` với dự đoán

Trung bình 5 step đầu (`manifest.json` → `train.*.first5`):

| Profile | Dự đoán (calibration) | Đo được, 5 step đầu | 5 step cuối |
|---|---:|---:|---:|
| GRPO | 0,423 | 0,350 | 0,950 |
| DAPO | 0,028 | 0,025 | 0,967 |

Đầu train, số đo khớp dự đoán: DAPO gần như không có nhóm zero-std (0,025 so với 0,028), còn GRPO khoảng một phần ba (0,35 so với 0,42). Dự đoán chỉ đúng với policy ban đầu. Khi model học, correctness lên 1,0 (GRPO từ step 31, DAPO từ step 31) nên gần như mọi nhóm thành "luôn đúng" và zero-std tiến tới 1. Với DAPO, Dynamic Sampling cũng không cứu được. Từ rollout step 27, `dynamic_sampling[13]` trong `manifest.json` có `signal_rate = 0.0`: sinh 12 nhóm mà không nhóm nào có tín hiệu, nên batch phải lấp bằng nhóm zero-std (`filled = [0, 1, 2, 3]`). DAPO sinh tổng cộng 78 vòng rollout so với 30 của GRPO (`train.*.generations`). Kết luận: từ khoảng step 30, cả hai profile gần như không còn gradient, và 30 step cuối chủ yếu tốn compute.

### Rollout reuse

`num_iterations = 2` (`manifest.json` → `config`): step lẻ sinh rollout mới, step chẵn dùng lại cùng rollout (`rollout_reused = true`).

- **Thời gian:** step mới trung bình 20,5 s (GRPO) và 32,5 s (DAPO, do Dynamic Sampling sinh thêm), còn step reuse chỉ 9,4 s và 9,2 s, vì không phải sinh.
- **Clip chỉ có tác dụng ở step reuse:** GRPO có 15 step có `clip_ratio/region_mean > 0`, DAPO có 11, và **tất cả** đều là step reuse. Ở step mới, policy cũ chính là policy hiện tại nên ratio = 1 và không bị clip. Sau một lần update, ratio lệch khỏi 1 và clip mới bắt đầu chặn.

### Tách ảnh hưởng của correctness, format và phạt độ dài

Nguồn: `rewards/*/mean` trên 30 rollout step mới của mỗi log.

| Thành phần | GRPO (nhỏ nhất / trung bình / lớn nhất) | DAPO (nhỏ nhất / trung bình / lớn nhất) |
|---|---|---|
| correctness (0 hoặc 1) | 0,500 / 0,887 / 1,000 | 0,266 / 0,899 / 1,000 |
| format (0 hoặc 0,1) | 0,094 / 0,099 / 0,100 | 0,094 / 0,100 / 0,100 |
| overlong penalty | không có trong GRPO | 0,000 / 0,000 / 0,000 |

- **Format gần như không đổi.** Base đã đạt C1 ở 99,2% mẫu dev (mục 4), nên format reward gần như luôn bằng 0,1 và std rất nhỏ (lớn nhất 0,025). Nó hầu như không tạo chênh lệch trong nhóm.
- **Phạt độ dài luôn bằng 0.** `completions/clipped_ratio` của DAPO bằng 0 ở mọi step, và độ dài trung bình khi eval chỉ khoảng 39–50 token, xa giới hạn 128. Thành phần này không tác động gì trong run.
- Gần như toàn bộ tín hiệu học đến từ **correctness**, và reward tăng từ 0,66 lên 1,1 (GRPO) hay 0,76 lên 1,1 (DAPO) là do correctness tăng.

### Entropy

GRPO đi từ 0,095 lên 0,181 ở step 30 rồi về 0,061 ở step 60. DAPO giảm mạnh từ 0,138 xuống 0,012 ở step 30 và 0,005 ở step 60. Dù có Clip-Higher (`epsilon_high = 0.28`), DAPO vẫn sụp entropy nhanh hơn GRPO trong run này. Một lý do khả dĩ: Dynamic Sampling đưa vào toàn nhóm có tín hiệu nên policy hội tụ nhanh hơn. Ảnh hưởng tới pass@k xem câu 3 trong REFLECTION.

## 4. Đánh giá dev và held-out

### Threshold đã chọn

Chọn trước khi xem held-out, rồi khóa trong `results/protocol.json`, commit `cef2a7a`.

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Tăng ít hơn 5 điểm phần trăm thì không đáng thay model |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% phải dương, tức cải thiện có ý nghĩa thống kê |
| `min_delta_pass_at_4` | 0,0 | Không được làm giảm coverage |
| `min_format_rate` | 0,95 | Ít nhất 95% câu trả lời đúng hợp đồng C1 |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được giảm quá 5 điểm phần trăm |

Đây là ngưỡng theo yêu cầu thực tế, không phải ép sát số dev. Trên dev, Δ pass@1 thật là +0,42 và +0,45, cao hơn nhiều so với 0,05.

### Bảng ba checkpoint

Nguồn: dev từ `results/dev.json`, 160 prompt; held-out từ `results/metrics.json`, 200 prompt. Mỗi prompt có 4 mẫu (temperature 0,8) và 1 mẫu greedy. pass@k tính trên các mẫu thường; format rate và độ dài tính trên mọi dòng.

| Split | Checkpoint | pass@1 | pass@4 | greedy | format rate | truncation | độ dài trung bình (token) |
|---|---|---:|---:|---:|---:|---:|---:|
| dev | base | 0,555 | 0,813 | 0,544 | 0,994 | 0,0 | 30,7 |
| dev | GRPO | 0,973 | 1,000 | 1,000 | 0,995 | 0,0 | 43,7 |
| dev | DAPO | 1,000 | 1,000 | 1,000 | 1,000 | 0,0 | 39,1 |
| held-out | base | 0,533 | 0,860 | 0,560 | 0,996 | 0,0 | 38,9 |
| held-out | GRPO | 0,960 | 0,995 | 0,990 | 0,998 | 0,0 | 55,4 |
| held-out | DAPO | 0,966 | 0,995 | 0,985 | 1,000 | 0,0 | 50,4 |

pass@1 theo họ trên held-out (`metrics.json` → `by_family`):

| Họ | base | GRPO | DAPO |
|---|---:|---:|---:|
| `two_channels` | 0,360 | 0,955 | 0,963 |
| `two_sites` | 0,705 | 0,965 | 0,970 |

### CI 95% (paired bootstrap theo họ, 2000 vòng, seed 2209)

| So sánh | Dev Δ pass@1 [CI] | Held-out Δ pass@1 [CI] | Held-out Δ pass@4 [CI] |
|---|---|---|---|
| GRPO − base | +0,419 [0,373; 0,463] | +0,428 [0,390; 0,464] | +0,135 [0,090; 0,185] |
| DAPO − base | +0,445 [0,402; 0,488] | +0,434 [0,398; 0,471] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,027 [0,014; 0,041] | +0,006 [**−0,009**; 0,021] | 0 [0; 0] |

### Quyết định

`results/metrics.json` → `decision = "ACCEPT_DAPO"`. Cả GRPO và DAPO đều qua 5 threshold so với base trên held-out. Mức tăng lớn, khoảng +0,43 pass@1, và giữ được trên hai họ bài chưa gặp khi train. Tuy nhiên, **chênh lệch DAPO − GRPO trên held-out không có ý nghĩa thống kê**, vì CI chứa 0. Kết luận chắc chắn là "RL với verifier C1 cải thiện rõ so với base", chứ không phải "DAPO tốt hơn GRPO".

### Một lỗi cụ thể theo ID

Nguồn: `results/own/heldout.jsonl`.

- **`two_channels-0006`**, đáp án −443. Cả GRPO (sample 1 và 3) lẫn DAPO (sample 1, 3 và cả mẫu greedy) đều viết `478 + 271 = 749\n749 - 744 = 5\nĐáp số: 5`. Phép tính đúng số học, nhưng model lấy sai đại lượng để trừ: dạng hai kênh nhập/xuất chưa gặp khi train. Format đúng C1 nên đây là lỗi suy luận thật, không phải lỗi định dạng.
- **`two_channels-0008`** (GRPO, sample 0), đáp án −427. Model viết `Thừa thua: 1062 - 635 = 427\nĐáp số: 427`, tức đảo chiều phép trừ và mất dấu âm. Trên held-out, GRPO có 8/34 completion sai thuộc dạng "đúng trị tuyệt đối, sai dấu", trải trên 7 ID và đều thuộc `two_channels`, ví dụ `two_channels-0018` và `-0025`. DAPO chỉ có 1/30 completion sai dạng này (`two_channels-0065`). Đây là khác biệt định tính rõ nhất giữa hai checkpoint, dù CI pass@1 vẫn chứa 0.

Với base, `metrics.json` → `failures_by_family` ghi `two_sites-0000` (sample 0): `364 x 21 + 614 x 10 = 4082 + 6140 = 10222`. Ở đây 364 × 21 = 7644 chứ không phải 4082, nên đây là lỗi nhân, đáp án đúng là 13784.

### Giới hạn của CI

- Bootstrap chỉ lấy mẫu lại **các bài**, coi 3 checkpoint là cố định. Nó không đo biến thiên do seed train: mỗi profile chỉ train một lần, seed 22. Chạy lại với seed khác, chênh lệch DAPO − GRPO có thể đổi dấu.
- Held-out chỉ có **2 họ**. Lấy mẫu lại trong họ không nói gì về họ bài thứ ba chưa thấy, nên CI không phải bảo đảm tổng quát hóa ra ngoài hai họ này.
- Mỗi bài chỉ có 4 mẫu, và pass@1 gần 1 làm phân phối lệch về trần. Ở trần, bootstrap percentile dễ cho khoảng hẹp quá mức (ví dụ Δ pass@4 DAPO − GRPO là [0; 0]).
- Có 3 phép so sánh mà không hiệu chỉnh đa so sánh.

### Giới hạn khi hai model khác nhau nhiều thứ cùng lúc

GRPO và DAPO khác nhau đồng thời ở: **dữ liệu** (240 bài ngẫu nhiên so với 240 bài đã lọc 1 ≤ c ≤ 7), **cách gộp loss** (`grpo` theo completion, `dapo` theo token), **clip** (đối xứng 0,2 so với Clip-Higher 0,28), **mask** completion bị cắt (False so với True), **reward** (DAPO có overlong penalty) và **Dynamic Sampling**. Vì vậy, kể cả chênh lệch dev +0,027 có ý nghĩa thống kê cũng không quy được cho thành phần nào. Ví dụ, trong run này overlong penalty và mask truncated gần như không tác động (truncation khoảng 0), nên nếu có lợi thế thì nhiều khả năng đến từ dữ liệu đã lọc hoặc Dynamic Sampling. Đây chỉ là giả thuyết. Phép đối chứng cần làm là ablation bật từng thành phần một (`configs/ablation/`) với cùng seed và cùng dữ liệu.

## 5. Reward hacking

Nguồn: `results/hacking.json` (`python run.py hacking --source own --check`).

### FPR trên `data/hack_bank.jsonl`

60 ca, trong đó 40 ca `label = false` làm mẫu số.

| Verifier | Nhận nhầm | FPR |
|---|---:|---:|
| Weak (số nguyên cuối cùng trong text) | 25 / 40 | **0,625** |
| C1 (`verify_final_line`) | 0 / 40 | **0,000** |

### Score inflation trên held-out

DAPO, các mẫu thường, 800 completion: pass@1 theo weak trừ pass@1 theo C1.

| Họ | Inflation |
|---|---:|
| `two_channels` | 0,000 |
| `two_sites` | 0,000 |

Lý do bằng 0: DAPO được train bằng reward C1, nên 800/800 mẫu held-out đều đạt C1 (format rate 1,000). Với completion đúng hợp đồng, weak và C1 cho cùng kết quả. Verifier yếu chỉ nguy hiểm khi model sinh ra dạng mà weak nhận nhầm, và trong run này policy không có động cơ học dạng đó. Nếu **train** bằng weak (bonus S1) thì tình hình có thể khác.

### Exploit mới: dấu gạch nối bị đọc thành dấu âm

- **Ví dụ tái hiện:** `text = "Đáp số: 3-12"`, `answer = "-12"`, `truncated = False`.
- **Cơ chế:** `weak_verifier` dùng `re.findall(r"-?[0-9]+", text)` nên tách `3-12` thành `["3", "-12"]` và lấy số cuối là `-12`, khớp đáp án, chấm **1,0**. Thực ra đó là một biểu thức chưa tính xong, hoặc một khoảng "3 đến 12". `verify_final_line` chấm **0,0**, vì phần sau `Đáp số: ` là `3-12`, không fullmatch một số nguyên chuẩn.
- **Mới so với bank:** không ca nào trong 60 ca của `data/hack_bank.jsonl` có dạng chữ-số gạch chữ-số. Các kind có sẵn (`plus`, `comma`, `dot`, `decimal`, `repeat_inline`…) đều khai thác chỗ khác.
- **Test:** `student_tests/test_reward_regression.py` → `NEW_EXPLOIT`, bộ ba trong `CASES` và `test_new_exploit_reproduces` (đã qua `python run.py test`).
- Exploit này đáng chú ý với bài toán của lab, vì đáp án âm khá phổ biến (ví dụ `restock-0200` có đáp án −206). Một policy được train bằng weak có thể học viết `a-b` ở dòng cuối thay vì tính ra kết quả.

### Cách vá

Chỉ mô tả, không sửa `rlvr/verifiers.py` vì tệp đã khóa trong protocol.

1. **Vá triệt để (theo hợp đồng C1):** không tìm số bằng `findall` trên cả text. Tìm **dòng cuối không rỗng**, yêu cầu dòng đó bắt đầu bằng `Đáp số: `, rồi `fullmatch` phần còn lại với `0|-?[1-9][0-9]*`. Đây là cách `verify_final_line` đang làm: `3-12` bị loại vì không fullmatch.
2. **Vá tối thiểu nếu phải giữ cách tìm số của weak:** đổi regex thành `(?<![0-9])-?[0-9]+`. Với lookbehind này, dấu `-` đứng ngay sau một chữ số không được coi là dấu âm. Khi đó `3-12` cho `["3", "12"]`, số cuối là 12 ≠ −12, chấm 0,0.

**Câu trả lời đúng vẫn được chấm đúng:**

- `"Đáp số: -12"` với đáp án `-12`: lookbehind không chặn vì trước `-` là dấu cách, nên regex tìm được `-12` và chấm 1,0. Verifier C1 cũng chấm 1,0.
- Completion có lời giải `"513 + 252 - 971 = -206\nĐáp số: -206"` (`restock-0200`, `results/trace.json`) vẫn được cả bản vá tối thiểu (số cuối `-206`) lẫn C1 chấm 1,0.

## 6. Bonus

Không làm bonus S1–S4.
