# Haber Sınıflandırma Projesi — AI / LLM (XLM-R / mRoBERTa) Katmanı

Güncel ve detaylı dokümantasyon (MVP odaklı, üretime evrilebilir)

Bu doküman, XLM-Roberta tabanlı çok dilli haber sınıflandırma katmanını pratik, test edilebilir ve üretime evrilebilir şekilde ele alır. Haber verisine özgü veri sağlığı, zaman-tabanlı split, uzun metin işleme, kalibrasyon/abstain ve drift izleme gibi kritik başlıklar somutlaştırılmıştır. LoRA/PEFT, ONNX, quantization, cache, monitoring ve human-in-the-loop gibi hafif üretim fikirleri ile minimal frontend+backend entegrasyon örnekleri de içerir.

---

## 1) Amaç & Kapsam (kısa)

- Amaç: Çok dilli (ör. tr, en, de) haberleri 3 sınıfa otomatik atamak: bilim-teknoloji, siyaset, ekonomi.
- Kapsam: model seçimi, veri pipeline, fine-tuning, inference API, kalite/izleme, opsiyonel aktif öğrenme.
- Hedef: Düşük gecikme, güvenilir sonuç, çok dilli yönetim; üretimde izlenebilir ve geri alınabilir yayın.

---

## 2) Model Seçimi — Neden XLM-Roberta (mRoBERTa)

- Başlangıç modeli: xlm-roberta-base; gerekirse xlm-roberta-large.
- Neden: Geniş dil desteği, HuggingFace ekosistemiyle kolay entegrasyon, tek modelle çok dilli performans.
- Alternatifler: distil-XLM-R (daha hafif), PEFT/LoRA ile parametre-verimli fine-tuning, distillation.

---

## 3) Veri: Toplama, Etiketleme, Şema ve Sağlık

### 3.1 Kaynaklar
- İç kaynak: RSS/API’den toplanmış haberler (kendi pipeline).
- Harici yardımcı setler (opsiyonel): AG News, DBPedia, kendi etiketlenmiş crawled set.

### 3.2 Şema (öneri)
CSV/Parquet alanları:
- id, title, body, label, language, source, section, url, published_at

Eğitimde title+body birlikte kullanımı önerilir (başlık, gövdeye göre daha yüksek sinyal taşır).

### 3.3 Etiketleme & Tutarlılık
- Tek-etiket (multiclass) başlangıç: 0/1/2 veya string etiketler.  
- Labeling guideline: sınır vakalar (ekonomi↔siyaset, bilim-teknoloji↔ekonomi), örnek bankası (yanlış pozitif/negatif örnekler), hızlı checklist.
- Weak supervision (opsiyonel): news portal “section”ı başlangıç etiketi; %10–20 insan gözden geçirme.

### 3.4 Veri Sağlığı ve Kaçar Veri Önleme
- Yakın-duplicate temizliği: MinHash/SimHash veya SBERT cosine ile neredeyse aynı haberleri tekilleştir.
- Zaman-tabanlı split: Train = eski aylar, Test = yeni ay (concept drift’i ölçmek için).  
- Kaynak sızıntısı: Aynı haberin ajans/portal varyantlarını farklı setlere düşürme.

### 3.5 Veri Split
- Train / Val / Test: 80 / 10 / 10 (stratified + zaman kısıtı).  
- Dil dengesi: Her split içinde her dilden yeterli örnek.

---

## 4) Ön İşleme (Preprocessing)

- HTML temizleme: tag/script/style çıkar (BeautifulSoup). Boilerplate, “Devamını oku”, URL, RT gibi kalıpları ayıkla.
- Normalize whitespace, trim; unicode normalizasyonu (NFKC).
- Case: XLM-R SentencePiece ile çalışır; lowercasing yapma.
- Metin uzunluğu:  
  - max_length=256 kısa olabilir. Başlangıç: 384–512.  
  - Uzun gövde için: başlık + ilk 1–2 paragraf (lead) + [SEP] ayraç veya sliding window.
- Tokenizer: XLMRobertaTokenizerFast.from_pretrained('xlm-roberta-base')
- Label map:
  - LABEL_MAP = {0: 'bilim-teknoloji', 1: 'siyaset', 2: 'ekonomi'}
  - INV_LABEL_MAP = {v:k for k,v in LABEL_MAP.items()}

---

## 5) Fine-Tuning — Geliştirilmiş Training Script (özet)

Aşağıdaki örnek HuggingFace Trainer ile doğrudan kullanılabilir; class weights, early stopping, scheduler, seed ve eval-by-steps içerir.

```python
# train.py (özet, geliştirildi)
from datasets import load_dataset
from transformers import (
    XLMRobertaTokenizerFast, XLMRobertaForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import numpy as np
import torch
import os

MODEL_NAME = 'xlm-roberta-base'
MAX_LEN = 384  # haber için 384/512 önerilir
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

tokenizer = XLMRobertaTokenizerFast.from_pretrained(MODEL_NAME)

def preprocess(batch):
    # title varsa birleştir
    text = batch['text'] if 'text' in batch else None
    if 'title' in batch and 'body' in batch:
        merged = []
        for t, b in zip(batch['title'], batch['body']):
            t = (t or '').strip()
            b = (b or '').strip()
            merged.append(f"[TITLE] {t} [SEP] {b}" if b else f"[TITLE] {t}")
        text = merged
    assert text is not None, "Dataset'te text veya (title, body) kolonları olmalı."
    t = tokenizer(text, truncation=True, max_length=MAX_LEN)
    t['labels'] = batch['label']
    return t

ds = load_dataset('csv', data_files={
    'train': 'data/train.csv',
    'validation': 'data/val.csv',
    'test': 'data/test.csv'
})
ds = ds.map(preprocess, batched=True, remove_columns=ds['train'].column_names)

# Class weights (train dağılımından)
labels_train = np.array(ds['train']['labels'])
num_labels = int(labels_train.max()) + 1
counts = np.bincount(labels_train, minlength=num_labels)
weights = counts.sum() / np.maximum(counts, 1)
weights = weights / weights.mean()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

model = XLMRobertaForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
if torch.cuda.is_available():
    model.to(device)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro'),
        'precision_macro': precision_score(labels, preds, average='macro', zero_division=0),
        'recall_macro': recall_score(labels, preds, average='macro', zero_division=0),
    }

# Weighted loss için Trainer override
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.get("logits")
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

args = TrainingArguments(
    output_dir='./checkpoints',
    evaluation_strategy='steps',
    eval_steps=500,
    save_strategy='steps',
    save_steps=500,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=5,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.06,
    lr_scheduler_type='linear',
    fp16=torch.cuda.is_available(),
    gradient_accumulation_steps=1,
    gradient_checkpointing=True,  # bellek tasarrufu
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model='f1_macro',
    greater_is_better=True,
    seed=SEED,
    report_to=[]  # kapat
)

trainer = WeightedTrainer(
    model=model,
    args=args,
    train_dataset=ds['train'],
    eval_dataset=ds['validation'],
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
)

trainer.train()
os.makedirs('./models/model_v1', exist_ok=True)
trainer.save_model('./models/model_v1')
tokenizer.save_pretrained('./models/model_v1')
```

İpuçları:
- Küçük GPU’lar için LoRA/PEFT ile parametre-verimli fine-tuning (bkz. Bölüm 6).
- Advanced (opsiyonel): layer-wise LR decay; az veri senaryosunda alt katmanları kısmen dondur.

---

## 6) Daha Verimli Fine-Tuning: PEFT / LoRA (kısa örnek)

```python
# LoRA ile parametre-verimli fine-tuning
from transformers import XLMRobertaForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType

base = XLMRobertaForSequenceClassification.from_pretrained('xlm-roberta-base', num_labels=3)
peft_cfg = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=16, lora_alpha=32, lora_dropout=0.1,
    target_modules=["query","key","value","dense"]  # RoBERTa attention/dense
)
model = get_peft_model(base, peft_cfg)
model.print_trainable_parameters()
# Ardından Trainer ile normal eğitim yapılır (sadece LoRA katmanları eğitilir).
```

---

## 7) Değerlendirme & Ölçütler

- Ana metrikler: Macro F1, Accuracy, Per-class Precision/Recall.
- Per-language rapor: Dil bazlı confusion matrix ve F1.
- Karşılaştırmalar: title-only vs title+lead vs full-body.
- Cross-source ve time-split performans (genelleme testi).
- Dengesizlik: class weight veya focal loss.
- Kalibrasyon: Temperature scaling; sınıf bazlı threshold mümkünse.

---

## 8) Inference — Fonksiyon + FastAPI Servis

### 8.1 Uzun metin ve başlık desteği olan sınıflandırıcı

```python
# ml_service.py (özet, geliştirilmiş)
import torch
import torch.nn.functional as F
from transformers import XLMRobertaTokenizerFast, XLMRobertaForSequenceClassification

LABEL_MAP = {0: 'bilim-teknoloji', 1: 'siyaset', 2: 'ekonomi'}
MODEL_DIR = "./models/model_v1"
MAX_LEN = 384
WINDOW = 320
STRIDE = 256

device = 'cuda' if torch.cuda.is_available() else 'cpu'
tokenizer = XLMRobertaTokenizerFast.from_pretrained(MODEL_DIR)
model = XLMRobertaForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()

def _token_windows(text: str):
    toks = tokenizer(text, return_tensors='pt', add_special_tokens=True)['input_ids'][0]
    if len(toks) <= MAX_LEN:
        return [text]
    # Sliding window metin bazlı: yaklaşık karakter penceresi; pratikte token bazlı yapmak daha doğrudur.
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start+1500]  # kaba yaklaşık; gerekirse token bazlı pencereler uygula
        if not chunk:
            break
        chunks.append(chunk)
        start += 1200
        if len(chunks) > 6:  # güvenlik
            break
    return chunks

def classify_text(title: str, body: str | None = None, thresholds=(0.65, 0.15)):
    main = f"[TITLE] {title.strip()}"
    if body and body.strip():
        main += f" [SEP] {body.strip()}"

    chunks = _token_windows(main)
    probs_list = []
    with torch.no_grad():
        for ch in chunks:
            inputs = tokenizer(ch, truncation=True, max_length=MAX_LEN, return_tensors='pt').to(device)
            out = model(**inputs)
            probs = F.softmax(out.logits, dim=-1).cpu().numpy()[0]
            probs_list.append(probs)

    probs_avg = sum(probs_list) / len(probs_list)
    top2 = probs_avg.argsort()[-2:][::-1]
    pred_idx = int(top2[0])
    conf = float(probs_avg[pred_idx])
    margin = float(probs_avg[top2[0]] - probs_avg[top2[1]])
    label = LABEL_MAP[pred_idx]

    review_needed = (conf < thresholds[0]) or (margin < thresholds[1])
    return {
        "predicted_category": label,
        "confidence": round(conf, 4),
        "margin": round(margin, 4),
        "review_needed": review_needed
    }
```

### 8.2 FastAPI endpoint

```python
# app.py (özet)
from fastapi import FastAPI
from pydantic import BaseModel
from ml_service import classify_text

app = FastAPI()

class Req(BaseModel):
    title: str
    body: str | None = None
    lang: str | None = None  # sadece logging/izleme için

@app.post("/classify")
def classify(req: Req):
    res = classify_text(req.title, req.body)
    res["lang"] = req.lang
    return res
```

İsteğe bağlı:
- Batch inference: model(**batch_inputs) ile throughput artırma.
- Cache: sık tekrar eden başlıklar için LRU/Redis.
- Top-2 margin loglama; düşük marj için human review.

---

## 9) Dil Yönetimi & Fallback

- language alanını kaydet; yoksa langdetect/fastText ile tahmin.  
- XLM-R çok dilli: direkt inference genelde yeterli.  
- Düşük performanslı diller için opsiyonel çeviri (Helsinki-NLP/opus-mt-xx-en) → ek gecikme.  
- Model girdi dilini zorlamayın; lang bilgisini logging ve per-language metriklerde kullanın.

---

## 10) Güven & Güvenlik — Confidence, Thresholds, Human-in-the-loop

- Eşik örneği: conf ≥ 0.65 güvenli; 0.4–0.65 manuel inceleme; <0.4 düşük güven.  
- Margin tabanlı kural: margin < 0.15 ise review.  
- Human-in-the-loop: düşük güven veya rastgele örnekleri review queue’ya gönder.
- Aktif öğrenme örnekleme: least confidence, margin, entropy + diversity.

Örnek label_review şeması (Postgres):

```sql
CREATE TABLE label_review (
  id BIGSERIAL PRIMARY KEY,
  news_id BIGINT,
  title TEXT,
  body TEXT,
  predicted_label VARCHAR,
  predicted_confidence FLOAT,
  corrected_label VARCHAR,
  reviewer VARCHAR,
  reviewed_at TIMESTAMPTZ DEFAULT now()
);
```

---

## 11) Model ve Dataset Versioning & Release Checklist

- Model klasörleri: models/model_v1, model_v1.1, model_v2 …
- Model card (örnek):

```json
{
  "version":"v1",
  "date_trained":"2025-09-01",
  "dataset":"internal_news_v1",
  "num_params":"<...>",
  "metrics": {"accuracy":0.88,"f1_macro":0.82},
  "per_language": {"tr":{"f1":0.84},"en":{"f1":0.80}}
}
```

- Dataset card: tarihsel kapsam, kaynaklar, dil/sınıf dağılımı, dedup oranı, labeling rehberi özeti.
- Registry (opsiyonel): MLflow, DVC, HuggingFace Hub.

Release checklist:
1) Test set performansı, baseline karşılaştırması  
2) Per-language kritik metrikler  
3) Canary/blue-green deploy ile küçük trafikte test  
4) Rollback prosedürü ve otomasyon

---

## 12) Deployment & Performans Optimizasyonları

### 12.1 Basit (MVP)
- FastAPI + Uvicorn (single process); GPU varsa torch.cuda.

### 12.2 Orta/Üretim
- Gunicorn + Uvicorn workers, load balancer.
- Model server (TorchServe/Triton) veya FastAPI çoklu replika.
- Queue workers (Celery/RQ) ile batch işler.

### 12.3 Düşük-latency (özellikle CPU)
- ONNX export + ONNX Runtime
- Dynamic quantization (8-bit)
- Distillation (küçük öğrenci model)
- Batching (kısa buffer ile)

ONNX export (örnek):

```python
# export_onnx.py
import torch
from transformers import XLMRobertaTokenizerFast, XLMRobertaForSequenceClassification

MODEL_DIR = "./models/model_v1"
tokenizer = XLMRobertaTokenizerFast.from_pretrained(MODEL_DIR)
model = XLMRobertaForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

dummy = tokenizer("dummy text", return_tensors="pt", max_length=384, truncation=True)
torch.onnx.export(
    model, 
    (dummy["input_ids"], dummy["attention_mask"]),
    "model_v1.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={"input_ids":{0:"batch",1:"seq"}, "attention_mask":{0:"batch",1:"seq"}, "logits":{0:"batch"}},
    opset_version=13
)
print("Exported to model_v1.onnx")
```

Quantization (dynamic):

```python
# quantize_onnx.py
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("model_v1.onnx", "model_v1.int8.onnx", weight_type=QuantType.QInt8)
print("Quantized -> model_v1.int8.onnx")
```

---

## 13) İzleme, Metrikler ve Alarm

İzleme:
- Latency p50/p95/p99, Throughput (req/s)
- Prediction distribution (sınıf oranları)
- Confidence histogram, per-language performans
- Embedding tabanlı veri drift (Evidently, KS/MMD testleri)

Uyarılar:
- Sınıf dağılımında ani değişim (drift)
- SLA üstü latency
- Hata oranı artışı
- Düşük margin/low-confidence oranında artış

Araçlar:
- Prometheus + Grafana, logs: Loki/ELK

---

## 14) Test Planı ve Kalite Güvencesi

- Unit: preprocessing, tokenizer, label mapping (title+body birleştirme).
- Integration: model yükleniyor + örnek metinlerde inference.
- Regression: yeni model vs standard testset.
- E2E: API çağrısı, şema doğrulama, threshold/margin akışı.
- Validation: confusion matrix, per-class F1, per-language F1, time-based test.

---

## 15) Gizlilik, Lisans ve Etik

- Haber sağlayıcı kullanım şartları (republish, caching sınırlamaları).
- PII varsa anonimleştirme politikası.
- Bias kontrolleri: özellikle siyaset sınıfında yanlış pozitifler için süreç.

---

## 16) İnsan-in-the-loop & Aktif Öğrenme

1) Sampling: confidence < 0.6 veya yüksek entropy örnekler review queue’ya.  
2) UI: basit form (orijinal metin + predicted + dropdown corrected + save).  
3) Pipeline: düzeltmeler label_review ve retrain_dataset’e; per-X gün veya per-N örnek retrain.  
4) Retrain cadence: haftalık veya 2k yeni etiket.

---

## 17) Minimal Entegrasyon: Frontend / Backend (Hızlı)

API (FastAPI) — /classify  
Request:
```json
{ "title": "Merkez Bankası faiz kararını açıkladı", "body": "..." }
```
Response:
```json
{ "predicted_category": "ekonomi", "confidence": 0.91, "margin": 0.22, "review_needed": false }
```

Basit HTML/JS:

```html
<textarea id="title" placeholder="Başlık"></textarea>
<textarea id="body" placeholder="Metin (opsiyonel)"></textarea>
<button id="btn">Sınıflandır</button>
<pre id="out"></pre>
<script>
document.getElementById('btn').onclick = async () => {
  const title = document.getElementById('title').value;
  const body = document.getElementById('body').value;
  const res = await fetch('http://localhost:8000/classify', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({title, body})
  });
  document.getElementById('out').innerText = JSON.stringify(await res.json(), null, 2);
};
</script>
```

---

## 18) Proje Yapısı (Öneri)

```
news-ml/
├─ README.md                     # Hızlı başlangıç, kurulum, çalıştırma
├─ pyproject.toml                # (veya requirements.txt) bağımlılıklar
├─ .gitignore                    # data/models/cache gibi büyük dosyaları dışla
├─ data/                         # Eğitim/veri dosyaları (git-lfs veya DVC önerilir)
│  ├─ train.csv
│  ├─ val.csv
│  └─ test.csv
├─ models/
│  └─ model_v1/                  # Eğitilen model + tokenizer + model_card.json
├─ src/
│  ├─ __init__.py
│  ├─ train.py                   # Fine-tuning script (title+body, class weights, early stopping)
│  ├─ ml_service.py              # Tekil sınıflandırma fonksiyonu (top-2/margin, sliding window)
│  ├─ app.py                     # FastAPI /classify endpoint
│  └─ utils.py                   # Temizleme, label map, yardımcılar
├─ notebooks/
│  └─ 01_eda_and_error_analysis.ipynb   # EDA + confusion matrix + error analysis
├─ docker/
│  ├─ Dockerfile.ml              # Eğitim imajı
│  └─ Dockerfile.api             # API imajı
└─ configs/
   ├─ train.yaml                 # Hiperparametreler (max_len, lr, batch_size, epochs, class_weights)
   └─ inference.yaml             # Threshold/margin, max_len, batch/timeout vb.
```

Hızlı kurulum (Windows PowerShell):

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -U pip
pip install transformers datasets scikit-learn torch fastapi uvicorn peft onnx onnxruntime onnxruntime-tools onnxruntime-extensions onnxruntime-training
```

Çalıştırma:

```powershell
# Eğitim
python .\src\train.py

# API
uvicorn src.app:app --host 0.0.0.0 --port 8000

# ONNX export ve quant (opsiyonel)
python .\src\export_onnx.py
python .\src\quantize_onnx.py
```

---

## 19) İleri Seviye & Son Fikirler

- PEFT/LoRA: küçük GPU’larda en pratik yol; hızlı deneme + düşük maliyet.
- Distillation + ONNX + quantization: CPU üzerinde düşük maliyetli inference için kombinasyon.
- Confidence calibration: production karar güvenilirliği için önemli.
- Per-language specialized heads: genel model yetmezse shared encoder + dil başına classifier head.
- Model card ve dataset card: her sürümle birlikte yayın.
- A/B testing: yeni model sürümlerini az trafikte deneyip dağılımı izle.

---

## 20) Yol Haritası (MVP → Prod)

1) MVP: xlm-roberta-base ile 3 sınıf fine-tune; title+body; FastAPI endpoint; basit UI.  
2) İzleme & Threshold: latency + confidence/margin histogram; label_review queue.  
3) Optimizasyon: LoRA fine-tune (GPU maliyeti), ONNX/quant (CPU).  
4) Active Learning: düşük güven örnekleri etiketleyip periyodik retrain.  
5) Prod Harden: model/dataset registry, canary deploy, autoscaling, security & licensing checks, time-based cross-source testler.

---

## Ek — Hızlı Checklist (Yeni Model Sürümü)

[ ] Test set raporu (macro F1, per-class, per-language, time-split)  
[ ] Kalibrasyon (temperature scaling) ve eşiklerin güncellenmesi  
[ ] Model card + dataset card güncel  
[ ] Canary planı ve rollback notları  
[ ] Monitoring dashboard + alert tanımları  
[ ] Drift ve düşük margin oranı takibi etkin

---

## Son söz

Bu doküman, XLM-R tabanlı haber sınıflandırma katmanını, haber verisinin doğasına uygun veri sağlığı, uzun metin, kalibrasyon ve drift izleme gibi kritik unsurlarla güçlendirilmiş, uygulamaya hazır bir çerçeve olarak sunar.

