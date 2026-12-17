# MARTINI → FLUX Text-to-Image: kế hoạch tái lập và mở rộng

**Ngày:** 17/12/2026  
**Mục tiêu:** Giữ bài toán học một reward oracle từ nhiều surrogate rewards của MARTINI; chuyển sang mô hình FLUX Text-to-Image và kiểm tra liệu một reward mixer dùng chung, có điều kiện theo prompt, có cải thiện trên những prompt chưa thấy hay không.

## 0. Phạm vi và điều kiện kiểm chứng

Đây là **reproduction trên một backbone mới kèm extension kiến trúc**. Không gọi là exact reproduction của kết quả ImageNet trong paper: MARTINI gốc dùng MFM-XL2 (SiT-XL/2, ImageNet class-conditional, 256 px), còn kế hoạch này dùng một FLUX Flow Map có text conditioning. Giữ tách biệt hai nguồn thay đổi: (i) đổi generator và dữ liệu; (ii) đổi hàm kết hợp reward `g`.

Ba câu hỏi chính:

1. Trên cùng FLUX Flow Map và cùng FMRG, MARTINI linear/MLP còn tạo được cải thiện so với một surrogate riêng hoặc uniform mixing không?
2. Một `g` học chung trên nhiều prompt có khái quát sang prompt chưa thấy không?
3. Cho `g` thêm embedding prompt và tăng độ sâu có cải thiện **cả reward prediction lẫn ảnh sau guidance** khi ngân sách oracle như nhau không?

Không xem việc tăng điểm oracle trung bình là đủ: cần đo khoảng cách tới **oracle-tilted distribution**, mức bám prompt, chất lượng và đa dạng ảnh. MARTINI vẫn nhắm đến **một oracle scalar**; kế hoạch này chưa giải quyết Pareto coverage hay bảo toàn diversity bằng một objective riêng.

## 1. Thành phần và ký hiệu

Với prompt `c`, ảnh `x`, pretrained FLUX Flow Map và vector surrogate scores:

\[
\mathbf R(x,c) = [R_{\rm HPS}(x,c),R_{\rm IR}(x,c),R_{\rm CLIP}(x,c),R_{\rm Pick}(x,c)]\in\mathbb R^4.
\]

Oracle `R*(x,c)` là cùng một model VLM cho toàn bộ train/validation/test; bắt đầu bằng Skywork-VL-Reward-7B và giữ **prompt hỏi oracle, score extraction và chiều điểm số** cố định. Nếu mở rộng sang oracle Qwen khác, báo cáo thành thí nghiệm riêng.

Mục tiêu phân phối có điều kiện:

\[
q^*(x\mid c)\propto p_{\rm FM}(x\mid c)\exp\{\beta z(R^*(x,c))\}.
\]

`p_FM` là phân phối **thực tế của FLUX Flow Map không guidance**, được cố định cùng sampler và các thông số lấy mẫu trong mọi đối chứng. Ký hiệu `z` là phép chuẩn hóa **toàn cục** được cố định bằng oracle labels ở train/calibration prompts; tuyệt đối không ước lượng từ test labels hay từ các ảnh guided khi chạy inference. Cách này chủ ý khác chuẩn hóa theo từng pool ImageNet của paper và phù hợp hơn với unseen prompts. Lấy `β=1` làm mục tiêu kiểm tra chính, ghi rõ cách hiệu chuẩn score và lựa chọn strength `λ` của FMRG là hai việc khác nhau.

### Ba tầng công nghệ

| Tầng | Thành phần | Vai trò |
| --- | --- | --- |
| Generator | FLUX.1-dev + checkpoint Flow Map T2I tương thích | Dự đoán chuyển trạng thái / endpoint bằng pretrained weights; đóng băng |
| Guidance | FMRG | Dùng look-ahead endpoint, reward gradient và cập nhật latent trong sampling |
| Reward | MARTINI `g` | Ghép 4 surrogate scores thành một scalar để FMRG sử dụng |

**Không dùng MFM-XL2 của paper làm FLUX T2I**: checkpoint MFM-XL2 được train theo ImageNet class, không phải open-ended text prompts. Chốt checkpoint FLUX Flow Map, license, commit, sampler mode và API `X(t,s,z,c)` **trước khi thu thập dữ liệu**. Có thể sử dụng checkpoint FLUX Flow Map trong repo FMRG, nhưng phải xác nhận cấu hình 512 px, khả năng gradient, số NFE và tính tương thích với version của repo; không chỉ thay tên checkpoint. Nếu không có Flow Map kiểm chứng được thì dừng phần FMRG, không thay bằng một Euler endpoint rồi báo cáo như cùng thuật toán.

## 2. Những gì cần tái lập trước khi thử kiến trúc mới

Trong MARTINI gốc, `g` là tên hàm ghép reward, không phải một model thứ hai ngoài MLP. Các lớp đối chứng phải dùng **cùng pool, cùng prompt split, oracle labels, normalization, FLUX Flow Map, FMRG và seeds**.

| ID | Reward để guidance | Mục đích |
| --- | --- | --- |
| B0 | Không reward | Unsteered FLUX Flow Map |
| B1 | Best individual surrogate, chọn trên validation | Giới hạn lợi ích của một surrogate |
| B2 | Một surrogate được fit phi tuyến với cùng budget | Kiểm tra lợi ích của ghép nhiều tín hiệu so với calibration một tín hiệu |
| B3 | Uniform average của 4 scores đã chuẩn hóa | Baseline ghép không train |
| B4 | Global MARTINI linear: `wᵀR` | Baseline chính cho open-ended T2I |
| B5 | Global MARTINI MLP: `4→64→64→1`, Tanh | Baseline MLP theo paper, train chung nhiều prompts |
| O1 | Shared prompt-conditioned gated mixer | Extension chính |
| O2 | O1 + nonlinear residual MLP | Kiểm tra giá trị của capacity bổ sung |

**Lưu ý reproduction:** Paper fit `g` **riêng cho từng class–prompt pair**. B4/B5 là baseline *dịch sang T2I tổng quát*, không phải bản sao chính xác của cách fit theo pair. Tạo thêm một thí nghiệm nhỏ `per-prompt linear` trên các prompt đánh giá có nhãn để làm đối chứng “cần nhãn riêng cho prompt”; không dùng nó để tuyên bố khái quát zero-shot.

Trong paper, value feedback `n=32` được chia khoảng 26 train/6 chọn family; preference `M=128` rankings, mỗi ranking 8 ảnh, chia 96 train/32 chọn family. Hai chế độ dùng **hai loss tách biệt**, không cộng chung. Với FLUX open-ended, ngân sách oracle cần được cân lại theo **số ảnh được oracle chấm** chứ không chỉ đếm ranking queries.

## 3. Data protocol

### 3.1 Prompt splits

- Thu thập prompts có độ dài và nội dung đa dạng; gắn thẻ các nhóm: vật thể, số lượng, quan hệ không gian, màu, chữ trong ảnh, phong cách và mô tả phức tạp.
- Tách **train/validation/test theo prompt hoặc template family**, không chia ngẫu nhiên theo ảnh. Nếu nhiều prompt gần trùng cấu trúc hoặc paraphrase, đưa vào cùng split. Khóa danh sách prompt và seeds trước khi đánh giá.
- Bước pilot: 100 train + 20 validation + 20 test prompts, mỗi prompt 8 seeds unsteered. Pilot dùng để kiểm chứng pipeline và ước lượng chi phí, không công bố là chứng cứ đủ mạnh cho generalization.
- Bước benchmark: mở rộng sau pilot, ví dụ 1.000 train + 150 validation + 150 test prompts; số ảnh/oracle labels tối ưu theo pilot và ngân sách GPU. Dùng cùng một số seeds cố định cho mọi reward mixer ở test.

### 3.2 Cached scores và embedding

Mỗi ảnh unsteered lưu `{prompt_id, prompt, seed, generator_commit, flowmap_commit, latent_or_image_path, four_raw_surrogate_scores, oracle_score_if_labeled}`. Tính các surrogate đã đóng băng theo cùng image preprocessing và prompt, cache toàn bộ điểm; lưu thêm text embedding cố định. Normalization thống kê từ train/calibration pool; khi đánh giá unseen prompts không được dùng oracle test scores để chuẩn hóa input hoặc chọn `g`.

**Text embedding:** dùng frozen text encoder tương thích với FLUX, chọn rõ phép gộp từ token embeddings (masked mean pooling hoặc một pooled output thực sự được encoder cung cấp), dimension và projection. Không mặc định rằng mọi checkpoint FLUX đều trả `pooled embedding` với cùng ngữ nghĩa. Nếu thử CLIP và T5, coi là ablation có thay đổi representation.

### 3.3 Oracle feedback budgets

Cho thí nghiệm chính, thử **512 / 2.048 / 8.192 ảnh có oracle score để fit**, cộng một tập validation riêng, định lượng riêng chi phí oracle cho calibration/reference/test. Đây là budget gợi ý để quan sát scaling, không phải con số paper chứng minh đủ.

- **Value:** `n` ảnh được gán oracle scalar, tối thiểu vài ảnh/prompt trên nhiều prompt; tối ưu MSE.
- **Preference:** tạo ranking từ 8 ảnh **cùng một prompt**. Mỗi ranking có thể được tạo từ oracle scores + Gumbel noise `σ=0.5` như paper, hoặc từ annotator thật (phải báo cáo thành dataset khác). Đếm số ảnh *duy nhất* cần oracle chấm và số queries riêng. Nếu tái sử dụng ảnh qua rankings, kê cả số lượng và mức độ chồng lặp.
- Không coi `128 rankings × 8 ảnh` tương đương `32 value labels`. Hai phương án có ngân sách và thông tin khác nhau; chỉ so sánh ngang khi khớp **chi phí oracle score cho các ảnh duy nhất** hoặc báo cáo riêng hai đường cong chi phí.
- Tách hoàn toàn oracle labels dùng train/validation với các labels chỉ dùng để đánh giá phân phối. Nếu một reference pool được chấm oracle, phải ghi chi phí của pool này độc lập với ngân sách train mixer.

## 4. Mô hình `g` và objectives

### 4.1 Baselines theo MARTINI

Chuẩn hóa `R` bằng train-pool statistics. Linear value model dùng ridge regression; linear preference model tối ưu Plackett–Luce NLL có L2. MLP gốc có đầu vào 4 điểm, hai hidden layers 64 Tanh, scalar output; Adam `3e-3`, weight decay `1e-3`, full-batch như paper, sau đó điều chỉnh early stopping trên validation. Chọn family và hyperparameters trên validation prompts, không test prompts.

### 4.2 Extension chính: prompt-conditioned mixer

Cho frozen prompt embedding `e(c)`; dùng projection nhỏ `h_c=P_θ(e(c))`, và:

\[
\mathbf w_θ(c)=\mathbf w_0+A\tanh(Bh_c),\quad
g_θ^{\rm gate}(\mathbf R,c)=\mathbf w_θ(c)^\top z(\mathbf R).
\]

Đặt low-rank gate `r∈{8,16}`. Khởi tạo `A` bằng 0 để ban đầu đúng global linear baseline, rồi học adaptation theo prompt; cho phép hệ số âm như linear MARTINI. Không đưa vào ràng buộc softmax trừ khi có lý do phải đảm bảo monotonicity, bởi ràng buộc này thay đổi lớp hàm so với MARTINI.

Extension O2 thêm correction:

\[
g_θ(\mathbf R,c)=g_θ^{\rm gate}(\mathbf R,c)
    +\alpha f_ψ([z(\mathbf R);h_c]),
\]

với `fψ: (4+d_proj)→128→64→1`, SiLU, `d_proj=64` hoặc `128`, khởi tạo `α` gần 0 và regularize correction. Thử O1 trước O2. Chỉ mở rộng thành cross-attention lên text tokens nếu O1/O2 chứng minh text conditioning hữu ích; **ViT không phù hợp để xử lý chỉ bốn scalar và prompt embedding**. Dùng image ViT/DINO features là một thí nghiệm khác, khi đó cần đối chứng dự đoán oracle trực tiếp từ image/text features với ngân sách tương đương.

### 4.3 Loss và tối ưu

Value:

\[
\mathcal L_{\rm val}(θ)=\tfrac1n\sum_i
  (g_θ(\mathbf R(x_i,c_i),e(c_i))-R^*(x_i,c_i))^2
  +\lambda_{\rm reg}\Omega(θ).
\]

Preference cho một ranking `π` của tám ảnh cùng prompt:

\[
\mathcal L_{\rm PL}(θ)=
-\tfrac1M\sum_{j=1}^{M}\sum_{k=1}^{7}
\left[u_{j,\pi_k}-\log\sum_{\ell=k}^{8}e^{u_{j,\pi_\ell}}\right]
+\lambda_{\rm reg}\Omega(θ),\qquad
u_{j,i}=g_θ(\mathbf R(x_{j,i},c_j),e(c_j)).
\]

Train value và preference **thành hai runs riêng**. Giữ cố định FLUX Flow Map, text encoder và bốn surrogate networks. Train mixer trên cached scores, nên không cần backprop qua FLUX lúc fit `g`; khi inference FMRG-J thì vẫn cần gradient qua đường look-ahead → VAE decoder → surrogate networks → `g`.

**Gradient sanity check:** với một latent và prompt cố định, xác nhận `∇_{z_t} g` hữu hạn, khác 0, đúng chiều reward tăng dưới một bước nhỏ, không NaN tại decode/reward preprocessing. Báo riêng peak VRAM và thời gian cho một bước guidance.

## 5. FMRG trên FLUX

1. Khởi tạo cùng noise seeds cho mọi phương pháp, chạy FLUX Flow Map không guidance để kiểm chứng output.
2. Với trạng thái `z_t`, flow-map look-ahead sinh `\hat z_1 = X_φ(z_t,t,1,c)`; VAE decode thành `\hat x_1` ở resolution reward model chấp nhận.
3. Tính `r_t = g_θ(R_1(\hat x_1,c),…,R_4(\hat x_1,c),e(c))` rồi gradient theo `z_t` theo đúng FMRG mode đã chọn; cập nhật latent và chuyển bước qua cùng Flow Map.
4. Làm baseline với một surrogate trước, sau đó uniform, B4/B5, O1/O2. Chọn **một** mode FMRG của repo làm primary trước khi nhìn test. Nếu thử FMRG-J và FMRG-E, báo thành ablation riêng.
5. Đo chi phí thực tế theo forward/backward, số lần decode, reward-model evaluations, latency, peak VRAM; 5 hoặc 9 steps khác 32 transitions của MARTINI gốc, không gọi chúng là cấu hình tương đương chi phí.

### Guidance strength selection

Chọn `λ` trên validation prompts theo một nguyên tắc xác định trước. Hai báo cáo nên tách rõ:

| Chế độ | Cách chọn `λ` | Dùng để kết luận gì |
| --- | --- | --- |
| Deployable | Oracle-free: dựa vào reward-induced reference của chính `g` hoặc một validation protocol không đụng test oracle | Kết quả chính |
| Oracle-assisted | Chọn trên validation oracle reference, khóa lại rồi đánh giá test | Upper bound/reference cho sensitivity |

Không chọn `λ` riêng trên test bằng energy distance đến oracle-tilted reference. Rebuttal MARTINI đã bổ sung oracle-free strength selection trên ImageNet dưới Qwen3.8 sau khi reviewer chỉ ra điểm này; ghi rõ phương pháp triển khai có khớp revision hay chỉ là một protocol mới.

## 6. Ma trận thí nghiệm

### E0. Kiểm chứng sampler và bản tái lập trên FLUX

- FLUX Flow Map không guidance so với sampler mẫu của repo: chất lượng ảnh, prompt adherence, seeds, resolution, latency.
- FMRG với một reward duy nhất: gradient đúng, strength tăng vừa phải làm tăng reward, ảnh vẫn hợp lệ.
- Chạy B0–B5 để xác lập MARTINI linear/MLP trên backbone FLUX trước khi thử O1/O2. Đây là mốc reproduction thực tế.

### E1. Reward recovery và generalization

Cho B1–B5, O1, O2 cùng budget, báo `MSE` (nếu value), `PL NLL` (nếu preference), PCC/Spearman trên held-out images thuộc **held-out prompts**, cộng kết quả theo từng loại prompt. Với preference, đo PCC/MSE chỉ khi có oracle numerical scores dành riêng cho evaluation, không dùng số đó trong fitting.

Controls: xáo trộn embedding prompt giữa các mẫu train; bỏ prompt embedding khỏi O1/O2; dùng prompt embedding nhưng xáo ở test; giữ nguyên score vector của ảnh để xem prompt conditioning có tác động thật hay chỉ tăng capacity. Báo thêm within-prompt pairwise ranking accuracy.

### E2. Sample efficiency

Lặp E1 ở 512 / 2.048 / 8.192 oracle-labeled unique images. Đồ thị MSE/PCC hoặc PL NLL theo chi phí oracle, với 3 mixer-training seeds. Nếu deep mixer chỉ vượt linear ở mức nhiều labels, trình bày thẳng điểm hòa vốn.

### E3. Guided FLUX generation

Trên cùng test prompts + generation seeds, so sánh B0–B5 và O1/O2 theo oracle reward (để **đánh giá**, không để inference), sample quality, compositional prompt adherence và within-prompt diversity. Cố định image resolution, negative/positive prompt formatting, sampler transitions và công suất compute. Nếu một phương pháp cần số reward calls khác, báo quality–cost frontier thay vì coi là so sánh cùng chi phí.

### E4. Oracle-tilt fidelity

- Chọn một subset nhỏ cố định, ví dụ 10–20 test prompts, lấy unguided reference pool lớn cho từng prompt. Bắt đầu pilot 512/1.024 mẫu rồi tăng lên 2.048–8.192 nếu ESS cho phép. Không giả định 8.192 mẫu/prompt luôn đủ hay luôn khả thi.
- Chấm oracle **chỉ để xây dựng target/evaluation**: self-normalized weights `w_i∝exp(β z(R*_i))`; báo ESS, ESS/N, bootstrap variability và số prompt ESS quá thấp. Mọi baseline dùng **cùng một reference pool**.
- Tách hai lỗi: `KL(q*||q_g)` ước lượng bằng importance weighting trên unguided pool để đo chất lượng reward mixer; và DINOv2 energy distance / sliced W1 / oracle reward marginal gap giữa guided samples với oracle-tilted reference để đo sampler thực tế. Bản ước lượng KL cần nêu phương pháp và độ nhạy theo ESS.
- Bổ sung kiểm tra mode diversity: variance/trace hoặc pairwise DINO distance **trong cùng prompt**; oracle reward cao không suy ra phân phối đúng hay đa dạng tốt.

### E5. Kiến trúc và độ bền

- Linear, MLP paper, gate, gate+residual trên **cùng budget**.
- Low-rank gate `r=8/16`; residual tắt/mở; text embedding CLIP vs T5 nếu có; bỏ từng surrogate; calibrated single-surrogate.
- Oracle phụ (nếu chi phí cho phép) là thí nghiệm riêng: fit/test cùng oracle phụ; train trên Skywork rồi test Qwen chỉ là *cross-oracle transfer* diagnostic, không phải mục tiêu tối ưu gốc.
- So sánh với direct predictor từ frozen DINOv2 + prompt embedding ở cùng oracle budget để kiểm tra liệu các surrogate pretrained còn có lợi trong low-data regime như rebuttal của paper.

## 7. Quy tắc đánh giá và độ tin cậy

| Phép đo | Cách dùng | Giới hạn cần báo |
| --- | --- | --- |
| Held-out MSE/PCC/PL NLL | Chất lượng `g` | Chia theo prompt; không chỉ chia theo ảnh |
| Ideal tilt KL | Mismatch của reward `g` với oracle | Ước lượng bằng unguided pool; nhạy với ESS |
| DINO energy / sliced W1 | Khoảng cách phân phối guided–reference | Có thể bỏ sót thuộc tính ngữ nghĩa |
| Oracle reward gap & marginal KL | Mức khớp reward distribution | Reward cao hơn target có thể là overshoot |
| GenEval hoặc rubric kiểm tra bố cục | Bám prompt | Không thay thế diversity hoặc distribution distance |
| Within-prompt pairwise distance, variance | Đa dạng seed | Cần báo cùng prompt và matched seed budget |
| Latency, calls, VRAM | Chi phí triển khai | Tính cả decode và reward backward |

Chạy ≥3 seeds cho **training mixer**; đánh giá nhiều generation seeds theo prompt; bootstrap confidence intervals theo **prompt** để tránh đánh giá giả tạo do các ảnh cùng prompt tương quan. Lưu các prompt thất bại điển hình. Nếu dùng ESS cutoff, báo cả số bị loại và kết quả theo các cutoff khác nhau; đừng chỉ chọn tập ESS cao sau khi thấy kết quả.

## 8. Điều kiện qua từng giai đoạn

| Giai đoạn | Điều kiện hoàn thành trước khi chuyển bước |
| --- | --- |
| P0 — FMRG/FLUX hoạt động | Flow Map checkpoint đúng; unguided images hợp lệ; gradient và timing kiểm chứng |
| P1 — MARTINI trên FLUX | B4/B5 train được, val loss hữu hạn, test prompts tách biệt, baseline B0–B3 chạy cùng sampler |
| P2 — Kiến trúc mở rộng | O1/O2 có ablation prompt shuffle và budget-matched held-out recovery |
| P3 — Guided evaluation | Pre-register strength selection; hoàn tất matched prompts/seeds/cost và confidence intervals |
| P4 — Distribution study | Reference pool, ESS, oracle labeling cost, ideal-vs-realized fidelity đầy đủ |

**Go/no-go:** Nếu prompt shuffle không làm giảm hiệu quả hoặc gate không vượt global linear trên held-out prompts, phần prompt-conditioned deep mixer chưa được dữ liệu ủng hộ. Nếu recovery tốt hơn mà realized guidance không tốt hơn, cần kiểm tra gradient của `g`, FMRG, strength và reward hacking; không gộp hai kết quả thành một tuyên bố thành công.

## 9. Artifacts cần lưu

```text
configs/                  # model IDs, commits, preprocessing, normalization, loss, β, λ
data/prompts_{train,val,test}.jsonl
data/feedback_value.jsonl
data/feedback_preference.jsonl
data/score_cache.parquet
checkpoints/g_linear.pt
checkpoints/g_mlp.pt
checkpoints/g_prompt_gate.pt
checkpoints/g_prompt_residual.pt
results/reward_recovery.csv
results/guided_samples.csv
results/reference_ess.csv
results/distribution_fidelity.csv
results/cost.csv
samples/{prompt_id}/{method}/{seed}.png
report.md
```

Mỗi run ghi lại code commit, model checkpoint hash, text encoder, preprocessing, prompt IDs, random seeds, oracle-score budget, strength selection protocol, time, VRAM và số forward/backward. Không đưa oracle test labels vào training cache được đọc bởi trainer.

## 10. Những giả định cần kiểm chứng

1. **Checkpoint FLUX Flow Map và implementation FMRG tương thích.** FLUX velocity checkpoint thông thường không tự cung cấp `X(t,s)` như checkpoint Flow Map được distill.
2. **Bốn surrogate thật sự differentiable trong pipeline thực tế.** Các bước như quantization, chuyển sang PIL/NumPy hoặc nondifferentiable crop sẽ làm hỏng FMRG-J dù scoring offline vẫn chạy.
3. **Text embedding có ích ngoài bốn reward scores.** Vì các surrogate đã nhận prompt, `e(c)` có thể là thông tin dư. Prompt-shuffle ablation kiểm chứng đúng giả thuyết này.
4. **Feedback lớn hơn nhiều so với per-prompt MARTINI gốc.** Mạng chung học generalization trên nhiều prompt; phải trình bày chi phí oracle thực và sample efficiency theo budget.
5. **ViT chưa phải mặc định hợp lý.** Nếu input chỉ có bốn score và text embedding, thử mixer nhỏ trước. Thêm ViT image features thay đổi câu hỏi nghiên cứu từ *surrogate mixing* sang *direct reward prediction*, cần baseline cùng lớp thông tin.

## Nguồn gốc và đối chiếu

- [MARTINI paper, §3 và Appendix A–B](https://arxiv.org/html/2610.25502): loss, architectures, ImageNet protocol, `n=32`, `M=128`, một composition riêng theo class–prompt pair.
- [MARTINI OpenReview discussion](https://openreview.net/forum?id=ocEe9bLTQJ): tác giả xác nhận value/preference loss là hai regime riêng; rebuttal bổ sung calibrated single, DINO direct predictor, subset ablation và oracle-free guidance-strength selection.
- [FMRG code](https://github.com/jrrhuang/fmrg): kiểm tra chính xác Flow Map checkpoint, FLUX sampler, gradient mode và hiệu năng trên phiên bản sử dụng.
- [FLUX Flow Map checkpoint](https://huggingface.co/gabeguofanclub/flux-1-dev-flowmap-lsd): xác nhận model card, commit, license và inference API trước khi chạy.

**Quyết định triển khai:** bắt đầu với P0 và P1; chỉ sau khi MARTINI linear/MLP hoạt động trên cùng FLUX + FMRG mới so O1/O2. Thành công của extension đòi hỏi cải thiện trên *unseen prompts* ở cùng oracle budget và inference budget, không chỉ train loss thấp hơn.
