# SatisDive — Hướng dẫn reproduce main experiment (FLUX.1-dev)

> **Phạm vi:** Chạy **SatisDive method**, **1 backbone FLUX.1-dev**, trên **499 Pick-a-Pic prompts**, **4 ảnh/prompt** (dự kiến **1.996 ảnh**). **Không** chạy baselines, ablations, SANA, SD1.5, hoặc sweep Pareto. Đây là **một operating point**, không phải reproduce toàn bộ paper.
>
> **Nguồn:** [SatisDive repository](https://github.com/UCF-CRCV/SatisDive) · [README](https://github.com/UCF-CRCV/SatisDive/blob/main/README.md) · [FLUX preset](https://github.com/UCF-CRCV/SatisDive/blob/main/presets/flux.json).

## 1. Cấu hình chạy

| Thành phần | Giá trị |
|---|---|
| Generator | `black-forest-labs/FLUX.1-dev` |
| Reward | HPSv3 (`MizzenAI/HPSv3`; dependencies có Qwen2-VL-7B-Instruct) |
| Dataset | Pick-a-Pic, **đúng 499 prompts** theo subset paper |
| Candidates / prompt | `k=4` |
| Total expected | `499 × 4 = 1996` PNG |
| Resolution | `1024 × 1024` |
| Sampling steps | `28`, Euler + marginal-preserving SDE |
| Reward scoring steps | `4,8,12,16,20,24` |
| Tolerance `Δ` | `tau_relmax_offset=1.5` |
| SDE amplitude | `sde_a=0.3` |
| Diversity features | FLUX block `12`, image-token attention (`div_blocks=12`) |
| `lam_r`, `lam_d` | `1.0`, `1.0` |
| `step_size`, `delta_scale` | `1.0`, `1.0` |
| `beta_r`, `beta_d`, `delta`, `max_step` | `null` — code calibrates/defaults, **không** tự gán số |
| Reward ramp | `true` |
| Late-stage replacement | `clone_dud=true`, `clone_start_p=0.5` |
| Seed | `0` (seed per prompt = `0 + int(prompt_id)`) |
| GPUs | **2 CUDA GPUs**, logical GPU 0 cho generation, logical GPU 1 cho HPSv3 |

Giữ nguyên `presets/flux.json`, chỉ truyền `--prompts`, `--output`, `--delta 1.5`, `--seed 0`. Repo không pin revision của tất cả model weights; để reproduce nghiêm ngặt, ghi lại Git commit và Hugging Face revisions thực tế.

## 2. Yêu cầu trước khi chạy

- Linux, `git`, **Python 3.12**, `venv`, CUDA/PyTorch phù hợp driver, đủ bộ nhớ GPU và disk.
- Có quyền truy cập và đã chấp nhận điều kiện tải FLUX.1-dev và các model reward nếu bắt buộc; các weights có thể được tải khi chạy lần đầu, trừ khi đã cache.
- **Hai môi trường Python riêng**: generation và HPSv3; không trộn vì phiên bản Transformers phụ thuộc khác nhau.
- **Dataset:** phải có file `pickapic_499.jsonl` gồm **đúng prompt IDs và prompt text của benchmark paper**. Repo public **không cung cấp script chuẩn bị benchmark**; chọn tùy ý 499 prompt từ Pick-a-Pic sẽ **không** đảm bảo tương đương thí nghiệm gốc.

## 3. Clone code

```bash
git clone https://github.com/UCF-CRCV/SatisDive.git
cd SatisDive
# Ghi lại phiên bản code trước khi chạy
git rev-parse HEAD
```

Kiểm tra file cấu hình:

```bash
cat presets/flux.json
```

## 4. Tạo hai môi trường

Tại thư mục `SatisDive/`:

```bash
python3.12 -m venv .venv-generation
.venv-generation/bin/python -m pip install -r requirements.txt

python3.12 -m venv .venv-hpsv3
.venv-hpsv3/bin/python -m pip install -r requirements-hpsv3.txt
.venv-hpsv3/bin/python -m pip install --no-deps ./third_party/HPSv3
```

Thiết lập Python của reward worker (dùng **đường dẫn file executable nằm trong venv**, không resolve symlink sang system Python):

```bash
export SATISDIVE_REWARD_PYTHON="$PWD/.venv-hpsv3/bin/python"
export CUDA_VISIBLE_DEVICES=0,1
export SATISDIVE_WORKER_GPU=1
.venv-generation/bin/python check_environment.py flux
```

`check_environment.py` kiểm tra môi trường, **không load weights** và không chứng minh đã chạy GPU end-to-end thành công.

## 5. Chuẩn bị input prompts

Tạo file `data/pickapic_499.jsonl` với **một JSON object mỗi dòng**:

```jsonl
{"prompt_id":"0","prompt":"A detailed example prompt"}
{"prompt_id":"1","prompt":"Another detailed example prompt"}
```

**Hai dòng trên chỉ minh họa định dạng, không phải prompts thực của benchmark.** Mỗi dòng bắt buộc có `prompt_id` dạng **chuỗi chữ số** (tối đa 9 chữ số, không trùng) và `prompt` là chuỗi khác rỗng. Seed thực tế mỗi prompt là `seed + int(prompt_id)`, vì thế **thay đổi prompt IDs sẽ thay đổi randomness** ngay cả khi text giữ nguyên.

Kiểm tra schema và số lượng trước khi tốn GPU:

```bash
mkdir -p data
# Copy đúng benchmark vào data/pickapic_499.jsonl
.venv-generation/bin/python - <<'PY'
import json, re
from pathlib import Path
p = Path('data/pickapic_499.jsonl')
rows = [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
assert len(rows) == 499, f'Expected 499 prompts, got {len(rows)}'
ids = []
for r in rows:
    assert isinstance(r['prompt_id'], str) and re.fullmatch(r'[0-9]{1,9}', r['prompt_id'])
    assert isinstance(r['prompt'], str) and r['prompt'].strip()
    ids.append(r['prompt_id'])
assert len(set(ids)) == len(ids), 'Duplicate prompt_id'
print('PASS: 499 valid prompts; expected 1996 images')
PY
```

## 6. Dry-run để kiểm tra resolved config

```bash
.venv-generation/bin/python generate.py \
  --model flux \
  --prompts data/pickapic_499.jsonl \
  --output outputs/satisdive_flux_pickapic \
  --delta 1.5 \
  --seed 0 \
  --dry-run
```

Dry-run **không** tải model, không sinh ảnh. Đối chiếu `k=4`, `num_steps=28`, `tau_relmax_offset=1.5`, `score_steps=4,8,12,16,20,24`, `worker_gpu=1`.

## 7. Chạy main experiment

```bash
CUDA_VISIBLE_DEVICES=0,1 \
SATISDIVE_WORKER_GPU=1 \
SATISDIVE_REWARD_PYTHON="$PWD/.venv-hpsv3/bin/python" \
.venv-generation/bin/python generate.py \
  --model flux \
  --prompts data/pickapic_499.jsonl \
  --output outputs/satisdive_flux_pickapic \
  --delta 1.5 \
  --seed 0
```

**Quan trọng:** `--output` **phải là thư mục chưa tồn tại**; code từ chối overwrite. Nếu cần chạy lại, dùng output khác, ví dụ `outputs/satisdive_flux_pickapic_retry1`. Không tự ý thay đổi model/prompt/sampling settings khi chỉ muốn reproduce.

### Tùy chọn: chạy bằng Bash wrapper đã chuẩn bị

Nếu có file `run_satisdive_flux.sh` được cung cấp cùng guide, từ thư mục **cha** của `SatisDive`:

```bash
bash run_satisdive_flux.sh "$PWD/SatisDive/data/pickapic_499.jsonl"
```

Wrapper sẽ kiểm tra số prompts, clone nếu thiếu, cài hai môi trường, dry-run, chạy generation và đếm ảnh. **Chỉ dùng một trong hai cách chạy** (mục 7 hoặc wrapper), tránh chạy trùng.

## 8. Output và kiểm tra

Cấu trúc output dự kiến theo README:

```text
outputs/satisdive_flux_pickapic/
├── run.json
└── ours/
    ├── <prompt_id>/
    │   ├── sample_*.png        # 4 files
    │   └── diag.json
    └── ...                     # 499 prompt folders
```

Kiểm tra hoàn tất:

```bash
python - <<'PY'
import json
from pathlib import Path
root = Path('outputs/satisdive_flux_pickapic')
run = json.loads((root / 'run.json').read_text())
images = list((root / 'ours').glob('*/sample_*.png'))
prompts = {p.parent.name for p in images}
print('status:', run.get('status'))
print('images:', len(images), '/ 1996')
print('prompt folders:', len(prompts), '/ 499')
assert run.get('status') == 'complete'
assert len(images) == 1996
assert len(prompts) == 499
assert all(len(list((root / 'ours' / pid).glob('sample_*.png'))) == 4 for pid in prompts)
print('PASS')
PY
```

Lưu `run.json`, `diag.json`, commit SHA, prompt-file SHA256, reward versions và revision của checkpoints cùng kết quả.

## 9. Các kết quả nên báo cáo

| Output | Cách lấy | Public repo có script tính? |
|---|---|---|
| Generated images | `ours/<prompt_id>/sample_*.png` | **Có** |
| Per-prompt diagnostic | `ours/<prompt_id>/diag.json` | **Có** |
| Resolved configuration / hashes | `run.json` | **Có** |
| Mean / worst-candidate HPSv3 | Chấm lại từng PNG bằng reward model, sau đó aggregate theo prompt | **Không có evaluation pipeline** |
| SAT\(_\rho\) | Tỷ lệ prompts có reward của cả 4 candidates ≥ reward floor ρ | **Không** |
| Pairwise DreamSim | Trung bình pairwise distance của 6 cặp trong 4 ảnh mỗi prompt | **Không** |
| LPIPS | Tương tự trên các cặp ảnh, theo protocol paper | **Không** |

**Không được gán giá trị `rho`, preprocessing, hay reward aggregation tùy ý rồi gọi là reproduce chính xác.** Cần xác nhận đúng evaluation protocol từ paper trước khi so sánh số metric với bảng tác giả.

## 10. Tiêu chí hoàn thành và giới hạn

- [ ] Đúng subset **499 Pick-a-Pic prompts** với IDs đã cố định.
- [ ] Repo commit và model revisions được lưu.
- [ ] 2 GPU logical visible, 2 venv kiểm tra đạt.
- [ ] `--dry-run` trùng config FLUX preset.
- [ ] `run.json`: `status=complete`.
- [ ] **499** prompt directories, **4** ảnh mỗi prompt, **1.996** ảnh tổng.
- [ ] Có bảng metrics nếu đã viết riêng evaluation code.

**Giới hạn:** Reproduce này chỉ kiểm tra **một main configuration**; không tự tái tạo các bảng đối chiếu baselines hoặc Pareto frontier. Public release hiện **không có** scripts cho baselines, toy study, benchmark redistribution và evaluation, và README chưa xác nhận fresh-install GPU test. Giữ rõ các giới hạn đó trong report.
