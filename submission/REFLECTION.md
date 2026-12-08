# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | Xem [câu 1](#câu-1). |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | Xem [câu 2](#câu-2). |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | Xem [câu 3](#câu-3). |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | Xem [câu 4](#câu-4). |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Xem [câu 5](#câu-5). |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Xem [câu 6](#câu-6). |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Xem [câu 7](#câu-7). |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Xem [khai báo AI](#khai-báo-ai). |

## Câu 1

Một nhóm là zero-std khi cả 8 completion cùng đúng hoặc cùng sai:

P(zero-std) = p̂⁸ + (1 − p̂)⁸ = 0,95⁸ + 0,05⁸ ≈ 0,6634 + 3,9·10⁻¹¹ ≈ **0,663**.

Trong nhóm zero-std, mọi reward bằng nhau nên advantage Âᵢ = (rᵢ − mean)/(std + eps) = 0 với mọi completion. Khi beta = 0, loss chỉ còn số hạng policy gradient nhân với Â, nên **gradient của nhóm bằng 0**: nhóm đó chỉ tốn compute sinh rollout mà không đóng góp gì.

Đối chiếu với run (`results/own/*_log.jsonl`):

- Cuối train, correctness đạt 1,000 từ step 31 ở cả hai profile, tức p̂ còn cao hơn 0,95. `frac_reward_zero_std` trung bình 5 step cuối là 0,950 (GRPO) và 0,967 (DAPO) theo `manifest.json` → `last5`, cao hơn mức 0,663 của p̂ = 0,95, đúng như công thức dự đoán khi p̂ → 1.
- Ở GRPO, các rollout step mới từ step 31 trở đi có zero-std bằng 1,0 ở 9/15 step (31, 33, 39, 41, 45, 47, 53, 57, 59). Nửa sau của run gần như không có gradient. Điều này khớp với `clip_ratio/region_mean` bằng 0 ở cuối run.
- Đầu train, base có p̂ khoảng 0,56–0,66 nên zero-std thấp (GRPO 0,25 ở step 1, DAPO 0,0 ở step 1).

## Câu 2

Điểm tăng **gần như hoàn toàn nhờ tính đúng hơn**, không phải nhờ format.

Tính trên các mẫu thường (không tính greedy), chấm bằng `verify_final_line`, dữ liệu từ `results/own/dev.jsonl` và `results/own/heldout.jsonl`:

| Split | Checkpoint | Mẫu | Đạt C1 | Tỷ lệ C1 | Accuracy | **P(đúng \| đạt C1)** |
|---|---|---:|---:|---:|---:|---:|
| dev | base | 640 | 635 | 0,992 | 0,555 | **0,559** |
| dev | GRPO | 640 | 636 | 0,994 | 0,973 | **0,980** |
| dev | DAPO | 640 | 640 | 1,000 | 1,000 | **1,000** |
| held-out | base | 800 | 796 | 0,995 | 0,533 | **0,535** |
| held-out | GRPO | 800 | 798 | 0,998 | 0,960 | **0,962** |
| held-out | DAPO | 800 | 800 | 1,000 | 0,966 | **0,966** |

Base đã đạt C1 ở 99,2–99,5% mẫu, nên format chỉ có thể đóng góp tối đa khoảng 0,5–0,8 điểm phần trăm. Trong khi đó, P(đúng | đạt C1) tăng từ 0,535 lên 0,966 trên held-out. Log train cho cùng kết luận: `rewards/format_reward/mean` gần như luôn bằng 0,1 (nhỏ nhất 0,094), còn `rewards/correctness_reward/mean` tăng từ 0,56 lên 1,0.

## Câu 3

pass@1 đo xác suất **một** mẫu đúng, còn pass@4 đo xác suất **ít nhất một trong 4** mẫu đúng. Một checkpoint có pass@1 cao nhưng entropy thấp sẽ sinh 4 mẫu gần như giống hệt nhau. Khi nó sai, cả 4 mẫu cùng sai, nên pass@4 không tăng thêm. Ngược lại, một checkpoint đa dạng hơn có pass@1 thấp hơn nhưng có thể "trúng" ở một trong 4 lần thử, nên pass@4 cao hơn. Vì vậy hai xếp hạng có thể ngược nhau.

Đối chiếu với run:

- **Base** có pass@1 0,533 nhưng pass@4 0,860 trên held-out, chênh 0,327. Base đa dạng nên nhiều mẫu thử bù cho nhau.
- **DAPO** có entropy cuối train rất thấp, 0,005 ở step 60, so với GRPO 0,061 (`*_log.jsonl`). Trên held-out, pass@4 của DAPO và GRPO bằng nhau (0,995) dù pass@1 nhích nhẹ (0,966 so với 0,960). Lỗi của DAPO lặp lại giữa các mẫu: `two_channels-0006` sai giống hệt nhau ở sample 1, sample 3 và cả greedy (`478 + 271 = 749\n749 - 744 = 5`).
- Ở mức trần này, pass@4 không còn phân biệt được hai checkpoint. Nếu tiếp tục train cho entropy sụp thêm, có thể xảy ra trường hợp pass@1 tăng mà pass@4 giảm.

Thí nghiệm đối chứng đề xuất: eval cùng checkpoint DAPO với k lớn hơn (pass@16) và với temperature 0,8 so với 1,0, để đo mức "coverage" bị mất do entropy thấp.

## Câu 4

**Có chứa 0.** Trên held-out, DAPO − GRPO có Δ pass@1 = +0,006, CI 95% là [−0,009; 0,021] (`results/metrics.json` → `comparisons.dapo_minus_grpo`). Trên dev, CI là [0,014; 0,041] và không chứa 0, nhưng dev là dữ liệu dùng để chọn threshold.

**Sai số chuẩn với 200 bài:**

- Từ dữ liệu paired: độ lệch chuẩn của dᵢ = pass@1ᵢ(DAPO) − pass@1ᵢ(GRPO) theo từng bài là s_d ≈ 0,108. Chỉ 31/200 bài có dᵢ ≠ 0. Vậy SE ≈ s_d / √200 ≈ 0,108 / 14,1 ≈ **0,0076**, và 1,96 × SE ≈ 0,015, khớp với nửa độ rộng của bootstrap CI.
- Xấp xỉ bảo thủ nếu không ghép cặp, với p ≈ 0,5: SE ≈ √(2 × 0,25 / 200) = **0,05**, lớn hơn khoảng 6,6 lần. Ghép cặp theo ID giảm phương sai rất mạnh.

**Cỡ mẫu để phát hiện 3 điểm phần trăm** (α = 0,05 hai phía, power 80%, nên z = 1,96 + 0,84 = 2,8):

n ≈ (2,8 · σ_d / 0,03)²

- Giả định σ_d = 0,108, lấy từ run này với mô hình gần trần, ghép cặp và 4 mẫu mỗi bài: n ≈ **101 bài**.
- Giả định bảo thủ σ_d = 0,5 (một mẫu mỗi bài, độ chính xác khoảng 50%, hai model gần độc lập): n ≈ **2178 bài**.

Các giả định chính: các bài độc lập; σ_d không đổi khi thêm bài; hiệu ứng thật đúng bằng 3 điểm phần trăm. Mức chênh đo được +0,006 nhỏ hơn 3 điểm phần trăm nhiều, nên 200 bài là không đủ để phát hiện một hiệu ứng nhỏ như vậy. Thêm nữa, cỡ mẫu này chưa tính biến thiên do seed train.

## Câu 5

Vì dữ liệu, loss, clip, mask, reward và Dynamic Sampling cùng đổi giữa GRPO và DAPO, chỉ có thể kết luận:

1. **Chắc chắn:** cả hai cấu hình RL với reward C1 đều tăng mạnh so với base (+0,43 pass@1 held-out, CI không chứa 0), và tổng quát hóa sang 2 họ bài chưa gặp.
2. **Không thể kết luận:** thành phần nào của DAPO tạo ra chênh lệch +0,027 trên dev, hay DAPO tốt hơn GRPO nói chung (held-out CI chứa 0, chỉ một seed).
3. **Gợi ý từ log, chưa phải kết luận:** overlong penalty và mask truncated gần như không tác động, vì `completions/clipped_ratio` của DAPO bằng 0 ở mọi step và truncation khi eval bằng 0. Các ứng viên còn lại là dữ liệu đã lọc, Dynamic Sampling, Clip-Higher và cách gộp loss theo token.

**Phép đối chứng kế tiếp trên dev:** chạy ablation từ GRPO, mỗi lần bật đúng **một** thành phần, với cùng seed và cùng 240 bài (`configs/ablation/`): `offline_sampling` (dữ liệu lọc), `online_sampling` (Dynamic Sampling), `clip_higher`, `token_loss`, `overlong`. Mỗi cấu hình chạy ít nhất 3 seed để tách biến thiên do seed. So Δ pass@1 so với GRPO bằng paired bootstrap trên dev. Nên làm `offline_sampling` trước, vì giả thuyết mạnh nhất là lọc dữ liệu (zero-std đầu train giảm từ 0,35 xuống 0,025).

## Câu 6

Khi train bằng verifier yếu, các metric cần báo động:

- **Khoảng cách giữa reward train và accuracy theo C1 trên dev:** nếu reward weak tăng mà pass@1 C1 đứng yên hoặc giảm, policy đang khai thác verifier. Đây chính là score inflation (`results/hacking.json`). Ở run C1 này inflation bằng 0,0, đó là mức nền để so.
- **Format rate theo C1 giảm,** hoặc dòng cuối không còn dạng `Đáp số: N`. Verifier yếu không đòi format, nên model có thể bỏ format.
- **Phân phối dạng đầu ra thay đổi:** xuất hiện nhiều mẫu `Mã phiếu: N`, `3-12` (exploit gạch nối), nhiều số liệt kê, hoặc lặp nhãn. Nên đếm theo các kind trong `hack_bank.jsonl`.
- **Độ dài và entropy bất thường:** completion dài ra để "rải" nhiều số, khiến khả năng số cuối khớp đáp án tăng lên. `completions/mean_length` và `completions/clipped_ratio` tăng là dấu hiệu.
- **FPR của verifier dùng làm reward:** weak có FPR 0,625 trên hack bank, nghĩa là 62,5% câu sai vẫn được thưởng.

**Reward train tăng chưa đủ để kết luận** vì reward chỉ đo "verifier đồng ý", không đo "đáp án đúng". Với FPR 0,625, tối ưu reward có thể đồng nghĩa với tối ưu exploit (định luật Goodhart). Ngoài ra, reward train đo trên dữ liệu train và có rollout reuse, chứ không phải trên dữ liệu giữ riêng. Phải đánh giá bằng verifier chặt (C1) trên dev hoặc held-out, kèm CI.

Thí nghiệm đối chứng: bonus S1, train `--variant weak` cùng seed 22 rồi so với run C1 này về `frac_reward_zero_std`, inflation theo họ và FPR.

## Câu 7

| Phương pháp | Chọn khi | Tín hiệu thu được | Ví dụ tác vụ |
|---|---|---|---|
| **RLVR** | Có thể kiểm tra đáp án **tự động và chắc chắn**, và base đã làm đúng được một phần (1 ≤ c ≤ 7 trên 8, để có zero-std thấp) | Reward từ verifier: đúng hoặc sai, kèm format | Bài toán tồn kho như lab này; sinh SQL chấm bằng cách chạy truy vấn; sinh code chấm bằng unit test |
| **SFT** | Có **lời giải mẫu** chất lượng, cần dạy format hoặc kỹ năng mới mà base gần như chưa làm được (c ≈ 0, RL không có tín hiệu) | Cặp (prompt, đáp án mẫu) | Dạy định dạng báo cáo nội bộ; dạy gọi một API mới |
| **DPO** | Không có verifier tự động nhưng người dùng **so sánh được** hai câu trả lời | Cặp (tốt hơn, kém hơn) theo sở thích | Giọng văn chăm sóc khách hàng; độ hữu ích hoặc lịch sự của câu trả lời |

Trong lab, base đã đạt C1 99% và đúng khoảng 55%, nên RLVR là lựa chọn hợp lý: verifier C1 có FPR 0,0 trên hack bank, và tín hiệu correctness đủ đa dạng lúc đầu. Nếu base chỉ đúng khoảng 0%, nên SFT trước rồi mới RLVR.

## Khai báo AI

- **Công cụ:** Claude Code (model Claude Sonnet 5.5) trong VS Code.
- **Phần đã dùng:**
  - Hướng dẫn chạy notebook trên Kaggle.
  - Viết `rlvr/metrics.py` (CP4) và `rlvr/hacking.py` (CP5).
  - Tìm exploit mới và viết test trong `student_tests/test_reward_regression.py`.
  - Đề xuất 5 threshold trong `ACCEPTANCE.yaml`. Mình đã đồng ý trước khi khóa protocol.
  - Tính số liệu từ log và soạn bản nháp `REPORT.md` và `REFLECTION.md`.
- **Cách kiểm lại:**
  - Code đã qua `python run.py check CP4`, `python run.py test` (84 test) và `python run.py hacking --source own --check`.
  - Mọi số liệu trong báo cáo được tính bằng script từ các tệp đã commit (`results/own/*.jsonl`, `results/dev.json`, `results/metrics.json`, `results/hacking.json`, `results/trace.json`), và đã chạy lại để đối chiếu.
  - Mình đã đọc lại các lập luận và chỉnh phần diễn giải cho đúng hiểu biết của mình.
