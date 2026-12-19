# twincore-lab

Mô phỏng đồ chơi của **serving MoE CPU–GPU khớp bit** (arXiv:2612.28716,
*TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for
Memory-Constrained MoE Models*, nộp 17/12/2026).

Ý tưởng của bài báo: expert MoE "lạnh" đẩy xuống CPU để tiết kiệm VRAM,
nhưng kernel CPU thường cộng theo thứ tự khác Tensor Core của GPU. Cộng
số thực không có tính kết hợp, nên logits trước khi sampling lệch ở
những bit cuối; khi khoảng cách top-2 nhỏ hơn độ lệch đó, greedy
decoding lật token, quỹ đạo tách khỏi bản tham chiếu GPU và prefix cache
đã lưu không còn khớp. TwinCore ánh xạ output channel lên lane AVX2 để
bắt chước số học GPU khớp từng bit, kèm eligibility gate và khôi phục
trên GPU tại chỗ dưới trần VRAM. Tác giả công bố (chưa tự tái lập ở đây):
batch 16 FP8 15 GiB đạt 156,1 tok/s (2,10× GPU staging, giữ 97,8%
throughput hybrid thường), BF16 2,34× staging, prefix reuse
114 → 272 token/request, time-to-first-visible-token −41,81%.

## Mô hình ở đây

Python thuần, làm tròn mantissa tường minh sau mỗi phép cộng
(`rnd(x, m)`: m = 23 ~ fp32, 10 ~ fp16, 7 ~ bf16, 3 ~ fp8). Các kernel
giảm tổng: tuần tự (CPU), cây cặp (GPU), lane strided kiểu AVX2, blocked,
split-k; oracle là tổng chính xác `math.fsum`. Ba tầng mô phỏng:

1. **Kernel**: phân phối |kernel_A − kernel_B| theo độ chính xác tích
   luỹ, chiều dot d, hệ số triệt tiêu κ = Σ|tᵢ|/|Σtᵢ|, FMA vs
   nhân-rồi-cộng, xấp xỉ SiLU bằng LUT.
2. **Quỹ đạo**: MoE đồ chơi có trạng thái (d = 16, vocab 32, 8 expert,
   2 lớp, top-2; expert lạnh chạy kernel lệch, expert nóng chạy kernel
   cây GPU), greedy 48 bước, token hồi tiếp vào trạng thái ẩn. Đo phân
   kỳ, độ dài tiền tố chung (prefix reuse), margin gate (gap top-2 <
   tol thì tính lại bước đó bằng kernel GPU chính xác).
3. **Chi phí serving**: staging (chuyển expert lạnh qua PCIe, chính xác),
   hybrid thường (CPU nhanh, không chính xác), twincore (CPU khớp bit,
   chậm hơn hệ số `exact_overhead`), oracle (mọi thứ trên GPU). Expert
   lạnh phân biệt mỗi bước bão hoà theo locality của router.

Số dưới đây là số mô phỏng đồ chơi, không phải số của bài báo; tham số
chi phí chọn ở vùng hợp lý nên tỉ số gần bài báo là trùng hợp của việc
chọn tham số, bảng 12 cho thấy độ nhạy.

## Phát hiện chính

- **Độ lệch kernel gần như luôn khác bit, nhưng độ lớn do độ chính xác
  tích luỹ quyết định.** d = 1024: 94–97% dot khác bit giữa tuần tự và
  cây ở mọi m; lệch trung vị (đơn vị logit, thang 1/√d) 3,3e-7 ở fp32,
  2,4e-3 ở fp16, 2,0e-2 ở bf16, 0,38 ở m = 3 — mỗi bit mantissa mất đi
  nhân độ lệch ~2×. Theo d, lệch bf16 tăng 4,9e-3 (d = 64) → 7,8e-2
  (d = 16384) dù đã chuẩn hoá 1/√d: κ tăng theo √d kéo độ lệch theo.
  Hệ quả: tích luỹ fp32 thì lệch thứ tự cộng gần như không bao giờ lật
  argmax (flip prob 0,000 ở mọi thang margin đã thử); câu chuyện khớp
  bit chỉ sống khi tích luỹ thật sự ở bf16/fp8 hoặc khi sai lệch đến từ
  dequant/activation chứ không phải thứ tự cộng.
- **Triệt tiêu κ quyết định flip, nhưng qua dấu của độ lệch chứ không
  qua độ lớn.** Ở độ lớn kết quả cố định, d = 1024, bf16: κ = 1 lệch
  trung vị 0,285 — lớn nhất bảng — nhưng lệch có dấu trung vị −0,285,
  tức thiên lệch hệ thống thuần tuý (cộng tuần tự nuốt các số hạng nhỏ
  vào tổng riêng đang lớn dần), và thiên lệch chung tự triệt tiêu giữa
  hai logit cạnh tranh: flip prob chỉ 0,023. κ = 37,5 lệch trung vị nhỏ
  hơn (0,035) nhưng dấu ngẫu nhiên (trung vị có dấu 0,000), flip prob
  0,104. **Đo |lệch| để đánh giá rủi ro lật token là đo sai đại lượng;
  phải đo phần lệch không tương quan giữa các logit.**
- **"Gần khớp bit" không tồn tại.** Lane AVX2 đúng nhưng thứ tự gộp ngang
  sai, blocked-32, split-k4/16: tất cả vẫn khác bit 80–87% dot và lệch
  trung vị chỉ nhỏ hơn kernel tuần tự ~1,7×. Khớp bit là tính chất
  toàn-hoặc-không của toàn bộ cây giảm tổng, gồm cả FMA vs nhân-rồi-cộng
  (khác bit 76–81% dot) và activation: SiLU LUT bước 0,25 sai tối đa
  1,2e-3, cùng bậc với lệch giảm tổng fp16 — sửa thứ tự cộng mà để
  activation xấp xỉ thì vẫn lệch.
- **Một lần lật là mất toàn bộ phần sau.** MoE trạng thái, 48 bước,
  12 seed: fp32 phân kỳ 0/12; fp16 1/12; bf16 cold = 0,5 phân kỳ 3/12
  (reuse 42,2/48), cold = 1,0 phân kỳ 6/12 (reuse 32,5/48); m = 5 reuse
  còn 21,8/48. Trạng thái ẩn cũng trôi liên tục ngay cả khi token chưa
  lật, nên rủi ro tăng theo thời gian chứ không hằng số mỗi bước. Sâu
  hơn không tệ hơn nhiều (1 lớp reuse 41,6 → 2 lớp 32,5 → 4 lớp 32,0):
  lớp đầu tiên đưa lệch vào là đủ. Sampling nhiệt độ cao *giảm* phân kỳ
  khi dùng chung RNG (temp 0 reuse 32,5 → temp 1,2 reuse 43,5): nhiễu
  Gumbel áp đảo margin nên nhiễu kernel tương đối nhỏ đi — khớp bit
  quan trọng nhất đúng ở greedy/nhiệt độ thấp, nơi người ta tưởng là
  "tất định nên an toàn".
- **Margin gate là phương án rẻ bất ngờ tốt, nhưng không đóng kín.**
  bf16 cold = 1,0, 16 seed: không gate phân kỳ 8/16, reuse 31,6/48.
  tol = 0,03 khôi phục 4,0% bước trên GPU → phân kỳ 3/16, reuse 42,6.
  tol = 0,1 khôi phục 13% → 1/16, reuse 45,6. Nhưng tol = 0,3 (khôi
  phục 31%) vẫn còn 1/16 phân kỳ: gap đo trên logits đã lệch và trạng
  thái ẩn đã trôi, nên gate nhìn thấy margin "an toàn" giả. Chỉ tol =
  1,0 (khôi phục 59%) mới sạch. Gate theo margin mua được phần lớn lợi
  ích khớp bit với vài % bước khôi phục, nhưng không thay được khớp bit
  khi cần bảo đảm tuyệt đối.
- **Số reuse của bài báo hàm ý flip rate ~0,9%/bước.** Đảo mô hình
  reuse kỳ vọng E = Σ(1−q)ⁱ: reuse 114 token ứng q ≈ 0,0075–0,0088
  tuỳ độ dài lịch sử giả định (256–2048), reuse 272 ứng q ≈ 0,0028–
  0,0037 ở lịch sử ≥ 512 — tức ngay cả bản khớp bit của bài báo vẫn còn
  q ~ 0,3%/bước trong mô hình này (hoặc lịch sử thật ngắn hơn 384, khi
  đó 272 gần như là trần). Khớp bit trên các bước *eligible* không phải
  khớp bit toàn phần; eligibility gate là nơi phần còn lại rò rỉ: nếu
  mỗi expert lạnh có xác suất hỗ trợ s, tỉ lệ bước batch-16 hoàn toàn
  eligible là s^24 — s = 0,95 chỉ còn 29% bước, s = 0,85 còn 2%.
- **Khớp bit thắng ở batch nhỏ–vừa, staging thắng lại ở batch lớn.**
  Mô hình chi phí: batch 16 twincore 2.082 tok/s = 2,05× staging
  (1.015), giữ 98,9% hybrid thường; batch 64 tỉ số còn 1,03×; batch 96
  staging thắng (3.170 vs 2.708) vì transfer bão hoà theo số expert
  phân biệt (locality 0,6: 5,9 expert ở batch 16, 6,0 ở batch 64) trong
  khi việc CPU tăng tuyến tính theo token. Thuế khớp bit
  (`exact_overhead` 1,12) gần như vô hình khi chưa CPU-bound (retention
  0,989 ở batch 16) và hiện nguyên hình khi CPU-bound (0,903 ở batch
  64 ≈ 1/1,12). Điểm giao nhau dịch mạnh theo kích thước expert/PCIe:
  expert 4 MB thì staging ngang twincore ngay ở batch 16, PCIe 8 GB/s
  thì twincore thắng 5,5×.
- **Ngay cả all-GPU cũng không bất biến theo batch.** Cùng một request,
  split-k4 vs tuần tự khác bit 97% dot, flip prob 0,038 ở bf16 — nếu
  kernel chọn split-k theo hình dạng batch, prefix cache có thể mất khớp
  giữa hai lần chạy cùng prompt trên cùng GPU, không cần CPU nào cả.
  Khớp bit xuyên máy là chưa đủ; cần bất biến theo batch nữa.

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test
python3 benchmarks/bench_twincore.py    # 15 bảng, ~3 phút
```

Không phụ thuộc ngoài thư viện chuẩn, Python ≥ 3.10.

## Giới hạn

MoE đồ chơi tuyến tính hoá nhiều thứ: expert là map tuyến tính + SiLU,
router tính chính xác, LM head luôn trên GPU, không có attention/KV
thật, margin top-2 mô hình hoá bằng phân phối mũ trong tầng kernel.
Mô hình chi phí là công thức đóng với tham số chọn tay, không đo phần
cứng thật. Kết luận định tính (thiên lệch hệ thống tự triệt tiêu, gate
rẻ nhưng hở, giao nhau theo batch, eligibility rò rỉ theo luỹ thừa) là
phần đáng tin; số tuyệt đối thì không.

## English summary

Toy simulation of TwinCore (arXiv:2612.28716), bit-exact CPU–GPU MoE
serving. Explicit mantissa rounding shows reduction-order logit
deviation is negligible under fp32 accumulation but flip-prone at
bf16/fp8; at fixed result magnitude the flip risk is driven by the
uncorrelated part of the deviation — low-cancellation sums deviate most
yet almost purely systematically, so competing logits cancel the bias
(flip 2.3% at κ=1 vs 10.4% at κ≈37). "Almost exact" kernels (wrong
horizontal combine, split-k, FMA mismatch, LUT activation) still differ
in 76–97% of dots. In a stateful toy MoE, bf16 cold experts diverge
6/12 greedy trajectories in 48 steps (prefix reuse 32.5/48); a margin
gate recovering 4% of steps on GPU cuts divergence to 3/16 but cannot
close it fully. The paper's 114→272 token reuse implies a residual
per-step flip rate around 0.3–0.9% under this model, consistent with
eligibility-gate leakage scaling as s^(batch·k). A cost model shows
bit-exact hybrid winning at small/mid batch and GPU staging winning
again at large batch as transfers saturate while CPU work grows
linearly; split-k choice alone breaks batch invariance even all-GPU.
