# NOTICE — Third-Party Components and Data

This repository is a hackathon prototype. The MIT `LICENSE` covers our original code and
documentation only. The following third-party assets and tools retain their own terms.
Verify exact versions and license texts from upstream before any redistribution.

## Model and tokenizer

- **DistilBERT base uncased** — `distilbert/distilbert-base-uncased`
  - License: Apache-2.0 (per model card).
  - Citation: Sanh, Debut, Chaumond, Wolf (2019), *DistilBERT, a distilled version of BERT:
    smaller, faster, cheaper and lighter*, arXiv:1910.01108.
  - We fine-tune this checkpoint on BANKING77; derived ONNX/PyTorch weights are our own
    training outputs and are published as release assets with a SHA-256 manifest.

## Dataset

- **BANKING77** — `PolyAI/banking77`
  - License: CC-BY-4.0 (per dataset card; verify at pinned revision).
  - Citation: Casanueva, Temcinas, Gerz, Vulić, Henderson (2020), *Efficient Intent Detection
    with Dual Sentence Encoders*, arXiv:2003.04807 / NLP4ConvAI@ACL 2020.
  - Attribution: BANKING77 was created by PolyAI. We use the public train portion to derive
    our own selection/OOF splits and hold the public test portion out for one-time reporting.
  - Synthetic probes (stress/OOS) are our own generated evaluation data and are marked as
    synthetic; they are not part of BANKING77.

## Software (primary)

| Component | Use | License (upstream) |
|---|---|---|
| PyTorch | Training / local FP32 reference | BSD-3-Clause |
| Hugging Face Transformers, tokenizers, datasets, accelerate, optimum / optimum-onnx | Fine-tuning, export, tokenization | Apache-2.0 |
| ONNX, ONNX Runtime | Portable CPU inference + dynamic INT8 | Apache-2.0 / MIT |
| FastAPI, Starlette, Pydantic, Uvicorn | Backend API | MIT / BSD-3-Clause |
| SQLite (via Python stdlib) | Feedback persistence | Public domain (SQLite) |
| NumPy, SciPy, scikit-learn | Numerical/calibration utilities | BSD-3-Clause |
| Prometheus client for Python | `/metrics` | Apache-2.0 |
| Node.js, Vite, React, TypeScript | Frontend build/runtime | MIT / Apache-2.0 |
| Tailwind CSS v4, shadcn/ui, Radix UI, lucide-react, Recharts | UI system and charts | MIT |
| Grafana k6 | Load testing (run as tool, not linked into the app) | AGPL-3.0 (tool); check terms for redistribution |
| Docker, Nginx, Modal | Packaging and hosting | Respective upstream/service terms |

## Services

- **Modal** — serverless hosting under our account; no Modal SDK is imported inside
  `backend/app/`.
- **Vercel** — static hosting for the built SPA.
- **Hugging Face** — public model and dataset hosting.

## Data protection note

No real customer data is collected for this prototype. Demo inputs should be synthetic or
public BANKING77 texts. Privacy defaults are documented in `docs/SECURITY_PRIVACY.md`.
