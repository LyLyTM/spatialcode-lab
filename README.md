# spatialcode-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **mã hoá không
gian gốc từ một ảnh RGB: prior ngữ nghĩa thắng cảm biến độ sâu nhiễu ở mọi
chỉ số trừ khi cảm biến rất chính xác, depth hỗ trợ chỉ cải thiện phần nhìn
thấy được, và vật bị che khuất là điểm mù chung của cả RGB lẫn depth map**
— lấy cảm hứng từ paper *Spatial Coding First Exam: Evaluating Native
Spatial Coding of VLMs in Metric Space* (Wanshui Gan và cộng sự,
arXiv:2612.39846, nộp 23/12/2026, https://arxiv.org/abs/2612.39846).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó **không**
> tái lập benchmark driving/indoor/tabletop, mô hình GPT-6.3 Astra, 5 mô
> hình depth chuyên dụng, 6 dataset, thí nghiệm Sim2Sim2Sim/Real2Sim2Real,
> hay bất kỳ số AbsRel/delta1/downstream nào của tác giả (abstract cũng
> không công bố số cụ thể). Lab tự hình thức hoá câu hỏi ở quy mô
> census/DP exact được.

## Mô hình

- Cảnh đồ chơi: ảnh 3×2 cột, độ sâu z ∈ {0, 1, 2} (0 gần nhất). Mỗi cột có
  11 trạng thái: trống; một voxel nhãn 1/2 ở một độ sâu; hoặc voxel trước
  ở z=0 che voxel sau ở z=2. Chiếu RGB của cột là nhãn mặt trước; depth
  map cho độ sâu mặt trước, không bao giờ thấy voxel bị che.
- Prior ngữ nghĩa: nhãn 1 thiên về gần, nhãn 2 thiên về xa (trọng số ái
  lực 5/2/1 theo độ sâu, đối xứng gương). Bốn chính sách: prior đều từ
  RGB; prior ngữ nghĩa từ RGB (tương tự VLM); cảm biến độ sâu nhiễu đơn
  độc (tương tự mô hình depth chuyên dụng, đúng 3/5); ngữ nghĩa + cảm
  biến (depth-assisted). Mỗi chính sách xuất bản dựng lại (tối thiểu sai
  số Hamming voxel kỳ vọng) và readout độ sâu (tối thiểu AbsRel kỳ vọng,
  hoặc mode hậu nghiệm cho kiểu chấm delta).
- Chương trình không gian: dãy primitive hộp trục song song
  `box(x0..x1, y0..y1, z0..z1, nhãn)`. Độ dài chương trình tối thiểu exact
  bằng DP phủ hộp trên mặt nạ voxel; chương trình xấp xỉ k hộp tối ưu
  bằng liệt kê toàn bộ ứng viên.

## Phát hiện chính (exact)

- **Mơ hồ nhân theo cột, depth map không xoá hết:** mỗi cột có vật có 5
  trạng thái cùng chiếu RGB, cảnh 6 cột có vật có 5⁶ = 15.625 cảnh cùng
  một ảnh RGB. Depth map hoàn hảo vẫn còn 3 trạng thái khi mặt trước ở
  z=0 (vật bị che: không có / nhãn 1 / nhãn 2) — gợi ý độ sâu cả 6 cột
  vẫn còn kỳ vọng 113,38 cảnh. Độ sâu metric không nhận dạng được từ RGB:
  4/10 trạng thái cột có vật dịch +1 độ sâu mà ảnh không đổi.
- **Prior ngữ nghĩa thắng cảm biến độ sâu:** Hamming voxel 0,2193 so cảm
  biến đơn độc 0,3561 (thua cả prior đều 0,3333); AbsRel 0,1765 so
  0,4824; delta đúng độ sâu 0,7059 so 0,6000; grasp vật nhãn 1 thành công
  0,8696 so 0,6000. Cảm biến chỉ thắng AbsRel của prior ngữ nghĩa khi độ
  chính xác > 35/41 ≈ 85,4% (AbsRel cảm biến = (1−acc)·41/34), thắng
  delta khi acc > 12/17 ≈ 70,6%. Đúng cơ chế abstract: hiểu ngữ nghĩa
  cảnh bù được cho thiếu depth, miễn prior khớp phân phối thật.
- **Depth hỗ trợ cải thiện phần nhìn thấy, không chạm phần bị che:**
  ngữ nghĩa + cảm biến Hamming 0,2105, AbsRel 0,1608, delta (mode readout)
  0,7824 — tốt nhất mọi chỉ số hình học. Nhưng nhận dạng vật bị che sau
  mặt trước nhãn 1: prior ngữ nghĩa 5/6, prior đều 0, cảm biến 0, và
  thêm cảm biến không đổi 5/6. Grasp cũng không tăng (0,8696 giữ nguyên)
  vì vật nhãn 1 vốn đã ở gần. Cảm biến nhiễu thuần (acc=1/3) bị bỏ qua
  exact; cảm biến yếu acc=1/2 làm delta *tệ đi* (0,7059 → 0,6912) trong
  khi AbsRel cải thiện — hai chỉ số không đi cùng nhau.
- **Readout tối ưu AbsRel sụp về độ sâu gần nhất:** với cả hai prior và cả
  hai nhãn, readout tối thiểu AbsRel kỳ vọng đều chọn z=0, vì AbsRel phạt
  ước lượng xa hơn ước lượng gần. Hệ quả: prior ngữ nghĩa và prior đều
  *bằng hệt nhau* về AbsRel (0,1765) và delta (0,7059) dù Hamming chênh
  lớn — thắng thua AbsRel/delta nằm ở readout, không chỉ ở bản dựng lại.
  Readout mode đánh đổi ngược: delta 0,7353 nhưng AbsRel 0,3137.
- **Prior sai hại Hamming, không hại AbsRel:** khi phân phối thật đảo
  ngược ái lực, prior ngữ nghĩa Hamming 0,5351 thua xa prior đều 0,3333,
  nhưng AbsRel vẫn bằng hệt 0,1765 nhờ readout sụp ở trên. Lợi thế "VLM
  thắng depth" là lợi thế của prior khớp, không phải của kiến trúc.
- **Chương trình ngắn hơn cảnh, greedy là tối ưu ở quy mô này:** census
  4.096 cảnh mỗi cột tối đa một voxel: độ dài chương trình tối thiểu phân
  phối 0–6 (đỉnh 3: 1.536 cảnh), nén trung bình 137/175 ≈ 0,783
  primitive/voxel. Greedy hộp lớn nhất bằng tối ưu trên toàn bộ 4.096
  cảnh đó và toàn bộ 14.641 cảnh trạng thái cột đầy đủ trên 4 cột.
- **Cùng ảnh RGB, độ dài chương trình trải 2–5:** 125 cảnh cùng chiếu
  (3 cột nhãn 1) có độ dài tối thiểu phân phối {2: 17, 3: 61, 4: 40,
  5: 7} — độ dài chương trình không suy ra được từ ảnh, và chương trình
  ngắn nhất tương thích với ảnh có thể sai lệch cấu trúc thật. Cảnh
  tabletop 11 voxel (slab + pillar + block) có chương trình tối thiểu 3;
  Pareto k hộp: sai số Hamming/chiếu là (11,6) → (5,3) → (1,1) → (0,0):
  hộp đầu tiên mua gần nửa độ chính xác.

## Chạy

```bash
python3 -m benchmarks.run          # 10 bảng benchmark exact, ~12 giây
python3 -m unittest discover -s tests   # 25 test, ~20 giây
```

## English summary

Exact rational (`Fraction`, standard library only) toy model of native
spatial coding from a single RGB image, inspired by arXiv:2612.39846
(abstract only; no author numbers reproduced). A 3×2-column voxel scene
with occlusion shows: RGB ambiguity multiplies per column (5⁶ scenes per
image) and a perfect depth map still cannot see occluded voxels; a
semantic prior beats a noisy depth sensor on Hamming/AbsRel/delta/grasp
until sensor accuracy exceeds 35/41; depth assistance improves visible
geometry but not occluded-object identification (5/6, prior-only); the
AbsRel-optimal depth readout collapses to the nearest depth, making
AbsRel/delta readout-dependent rather than reconstruction-dependent; a
mismatched prior harms Hamming badly while AbsRel stays identical; and
minimum box-program length (exact DP) compresses scenes to 0.783
primitives/voxel with greedy provably optimal on the full census, while
scenes sharing one RGB projection span program lengths 2–5.
