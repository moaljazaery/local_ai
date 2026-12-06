# Full Technical Study: Sovereign Local AI Server Architecture
**Stack:** **vLLM (`Qwen4-35B-A3B`)** + **RAGFlow 1.0** + **SearXNG**  
**Date:** December 2026

---

## 1. Executive Summary & Architectural Synergy

Combining **vLLM serving Qwen4-35B-A3B**, **RAGFlow 1.0**, and **SearXNG** produces an enterprise-grade, fully self-hosted **Agentic RAG + Live Web Research** platform with zero recurring per-token or search API costs and complete internal data sovereignty.

Why this exact triad works exceptionally well together:
1. **Inference Efficiency at 1M Context (`vLLM + Qwen4-35B-A3B`):** Released on December 4, 2026 under Apache 2.0, `Qwen4-35B-A3B` is a native multimodal Mixture-of-Experts (MoE) model with only **3B active parameters per token**, a **1,048,576-token (1M) context window**, and a hybrid linear/sparse attention layout. Through vLLM’s Day-0 optimizations (pinned host-RAM N-gram offloading, NVFP4 KV cache, and Multi-Token Prediction), it fits a full 1M context on a single workstation/server GPU at extreme decode speeds—making multi-step agent loops and massive document synthesis practical locally.
2. **Deep Document & Agent Orchestration (`RAGFlow 1.0`):** RAGFlow’s v1.0 release (November 2026) completely rewrote the backend in **Go** (replacing heavier Python orchestration and migrating queues/caching to NATS and Kvrocks). It handles the hardest problem in local AI—accurate ingestion of messy PDFs, tables, charts, and scans via **DeepDoc**—while providing hybrid search (BM25 + vector + reranking), clickable citations, MCP support, and an **Agentic Retrieval loop** with an evidence-sufficiency decision model.
3. **Private, Zero-Cost Live Grounding (`SearXNG`):** Static knowledge bases go stale. RAGFlow 1.0 includes a native **SearXNG Tool Component**, allowing agents to autonomously fall back to live web search without paying for Tavily/Perplexity APIs or leaking query intent to a single search vendor.

---

## 2. Deep-Dive Component Analysis

### 2.1 Inference Layer: vLLM + Qwen4-35B-A3B

Understanding `Qwen4-35B-A3B`’s unconventional architecture is critical for sizing server hardware correctly:

| Architectural Property | Specification | Operational Impact on Local Server |
| :--- | :--- | :--- |
| **Total vs. Active Params** | **~56.8B on disk** (35B MoE backbone + 20.5B N-gram table + 2B MTP + 0.45B ViT); **~3B active/token** (256 routed experts, top-8 + 1 shared) | Very fast decode (memory-bandwidth friendly), but **CPU/launch overhead** becomes visible—requires vLLM’s Rust frontend and CUDA graphs. |
| **Hybrid Attention (3:1)** | 40 layers = 10 blocks of **(3× Gated DeltaNet linear attention + 1× Qwen Sparse Attention [QSA])** | Only **10 layers** maintain a growing KV cache; the other 30 hold fixed-size recurrent states. |
| **Native NVFP4 KV Cache** | Trained natively for NVFP4 KV quantization (~3.6× smaller than BF16) | A full **1M-token context uses ~8 GiB of KV cache** instead of ~80 GiB. |
| **Engram (N-gram) Table** | 20.5B-parameter lookup table inserted at decoder layer 2 (reads only a few rows/token) | **vLLM keeps this 20.5 GB table in pinned host RAM** (async side-stream gather on NVIDIA). Saves >20 GB VRAM, **but demands ample system RAM**. |
| **Built-in MTP (Speculative)** | 2B Multi-Token Prediction head drafting 3 tokens per step | Cuts latency and boosts throughput significantly (up to ~514 tok/s single-stream on B300; ~77–110+ tok/s on workstation Blackwell/DGX Spark). |
| **Native Multimodality** | Text, Images, and Video via 27-layer ViT encoder | Enables RAGFlow to send complex charts, scanned pages, and visual documents directly to the same vLLM endpoint for VLM understanding. |

### 2.2 RAG & Agentic Layer: RAGFlow 1.0

* **Modernized Stack (v1.0.0):** Go API/Admin/Ingestor services, **NATS** (message broker), **Kvrocks** (cache & agent checkpoints), **MySQL** (metadata), **MinIO** (object storage), and choice of **Elasticsearch** (default) or **Infinity** (lower-overhead C++ vector/full-text engine).
* **Deep Document Understanding:** `DeepDoc` (CPU-based ONNX layout analysis, OCR, and table structure recognition in open-source v1.0), plus optional parsers (`Docling`, `MinerU 4`, `MonkeyOCRv2`).
* **Missing Piece You Must Include (Embeddings & Reranker):** `Qwen4-35B-A3B` is a generative VLM, **not** an embedding or reranker model. RAGFlow requires:
  1. **Local Embedding Model** (e.g., `BAAI/bge-m3` or `Qwen/Qwen3-Embedding-4B/0.6B`)
  2. **Local Reranker Model** (e.g., `BAAI/bge-reranker-v2-m3`)
  * *Best Practice:* Deploy Hugging Face **Text Embeddings Inference (TEI)** via RAGFlow’s built-in `tei-gpu` or `tei-cpu` Docker Compose profile, keeping VRAM overhead small (~1.5–4 GB).

### 2.3 Search Layer: SearXNG

* **Role:** Aggregates results from 70+ upstream engines (Google, Bing, DuckDuckGo, Wikipedia, arXiv, GitHub, etc.), stripping tracking parameters and returning clean, ranked metadata (title, URL, snippet, engine score).
* **Critical Configuration Requirement:** By default, SearXNG only enables `html` output; API calls with `?format=json` fail with **`403 Forbidden`**. You **must** enable `json` in `settings.yml`, pair it with **Valkey** for caching/throttling, and isolate it on an internal Docker network.

---

## 3. System Architecture & Data Flow

```text
                       [ End Users / API Clients / IDE MCP Clients ]
                                            │
                                    HTTPS (443 / TLS)
                                            ▼
                      ┌───────────────────────────────────────────┐
                      │   Reverse Proxy (Nginx / Traefik + SSO)   │
                      └─────────────────────┬─────────────────────┘
                                            │
   ═══════════════════════════ INTERNAL DOCKER NETWORK (ai-net) ═══════════════════════════
                                            │
                                            ▼
         ┌────────────────────────────────────────────────────────────────────┐
         │                       RAGFlow 1.0 Core Stack                       │
         │  ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐  │
         │  │ Go API / Web │◄─►│ Agentic Workflow │◄─►│ DeepDoc / Ingestor │  │
         │  │  & MCP Svr   │   │ (Decision Loop)  │   │  (CPU OCR/Tables)  │  │
         │  └──────┬───────┘   └────┬────────┬────┘   └─────────┬──────────┘  │
         │         │                │        │                  │             │
         │  ┌──────▼────────────────▼────────▼──────────────────▼──────────┐  │
         │  │  Elasticsearch / Infinity  |  MySQL  |  NATS  |  Kvrocks     │  │
         │  │  MinIO (Docs/Images)       |  TEI (Local Embeddings/Rerank)  │  │
         │  └──────────────────────────────────────────────────────────────┘  │
         └───────────────┬─────────────────────────────────────┬──────────────┘
                         │ OpenAI-Compatible API               │ HTTP GET (?format=json)
                         │ http://vllm:8000/v1                 │ http://searxng:8080/search
                         ▼                                     ▼
     ┌───────────────────────────────────────┐   ┌───────────────────────────────┐
     │       vLLM Inference Server           │   │        SearXNG Engine         │
     │  Model: Qwen/Qwen4-35B-A3B-FP8        │   │  • JSON API Enabled           │
     │  • GPU: 35B MoE + NVFP4 KV + MTP-3    │   │  • Valkey Cache               │
     │  • Host RAM: 20.5 GB Pinned N-gram    │   │  • No External Exposure       │
     │  • Parsers: qwen4 tool + reasoning    │   └───────────────┬───────────────┘
     └───────────────────────────────────────┘                   │ Outbound HTTPS Only
            (Zero External Internet Needed)                      ▼
                                                       [ Public Web Engines ]
```

### Typical Agentic Query Lifecycle
1. **Query Intake:** User submits a complex question (or uploads a diagram/PDF) into RAGFlow 1.0.
2. **Internal Grounding:** RAGFlow encodes the query via **TEI**, runs hybrid vector + BM25 search against **Elasticsearch/Infinity**, and reranks top chunks.
3. **Evidence Sufficiency Check:** RAGFlow 1.0’s agentic loop invokes **Qwen4-35B-A3B** (via vLLM) to judge whether internal documents are sufficient.
4. **Autonomous Web Fallback:** If data is missing or requires real-time info, Qwen4 emits a structured XML tool call (`--tool-call-parser qwen4`) targeting the **SearXNG** component.
5. **Synthesis & Citation:** SearXNG returns JSON hits; optionally, RAGFlow’s crawler fetches full page text; Qwen4 synthesizes the final response grounded in both private documents and live web sources with clickable citations.

---

## 4. Hardware Sizing & Tiered Server Blueprints

### The Memory Formula (Critical Planning Step)
Do **not** size this server by GPU VRAM alone. For `Qwen4-35B-A3B-FP8` on vLLM + RAGFlow 1.0:
* **GPU VRAM:** ~38–42 GB (FP8 backbone + BF16 attention projections + vision tower + MTP head) + **KV Cache** (~8 GiB per 1M tokens in NVFP4) + **TEI Embeddings/Reranker** (~2–4 GB if co-located on GPU).
* **Host System RAM:** **20.5 GB** (pinned host memory for Qwen4’s N-gram table) + **16–32 GB** (RAGFlow 1.0, Elasticsearch/Infinity, DeepDoc CPU workers, OS, Docker overhead). **Minimum safe host RAM: 64 GB; Recommended: 128 GB+.**
* **CPU:** 8–16+ modern cores (DeepDoc OCR/layout runs on CPU in open-source RAGFlow 1.0, and vLLM’s 3B-active decode loop benefits from fast single-thread CPU dispatch).
* **Storage:** Fast NVMe Gen4/Gen5 SSD (model checkpoints ~40–75 GB, Docker images ~25 GB, Elasticsearch indices + uploaded documents).

### Tiered Deployment Matrix

| Spec | Tier 1: Prosumer / Lab (1–5 Users) | Tier 2: Production SMB / Team (10–30 Users — *Recommended*) | Tier 3: Enterprise HA Cluster (50+ Users) |
| :--- | :--- | :--- | :--- |
| **GPU(s)** | **2× RTX 3090/4090 (48 GB)** *or* **2× RTX 5090 (64 GB)** *or* **1× RTX PRO 5000 (72 GB)** | **1× RTX PRO 6000 Blackwell (96 GB)** *or* **1× H100/H200 (80–141 GB)** *or* **1× AMD MI350X/MI355X** *or* **1× NVIDIA DGX Spark (128 GB unified)** | **2×–4× H200 / B200 / RTX PRO 6000** (scale via **Data Parallel replicas**, not excessive TP) |
| **Model Precision** | `Qwen4-35B-A3B-FP8` (on 48–72 GB) or **AutoRound INT4 / W4A16** (~22 GB weights on single 32 GB RTX 5090) | Official **`Qwen/Qwen4-35B-A3B-FP8`** (BF16 attention + FP8 experts) + **NVFP4 KV Cache** | Official **FP8** or **BF16** (with MXFP4/FP8 experts) + **NVFP4 KV Cache** |
| **Context Budget** | 64K – 256K tokens | **256K – 1,048,576 (1M) tokens** | **1M tokens**, high concurrency (32–64+ seqs) |
| **System RAM** | 64 – 128 GB DDR5 | **128 – 256 GB ECC DDR5** | 256 – 512 GB ECC DDR5 (per inference node) + dedicated 64 GB RAGFlow/DB node |
| **CPU** | 12–16 Core (Ryzen 9 / Xeon W) | 16–32 Core (EPYC / Xeon / Grace) | Dual-node separation (CPU-heavy DeepDoc node + GPU inference node) |
| **Storage** | 2 TB NVMe Gen4 | 2× 4 TB NVMe Gen4/5 (RAID-1) | Enterprise NVMe RAID-10 + S3/MinIO cluster |
| **Expected Decode** | ~70 – 150 tok/s (single req) | ~80 – 250+ tok/s (single req); high batched throughput | 300 – 500+ tok/s per replica (Blackwell/MI355X) |

> **Note on Single 24 GB GPUs (e.g., 1× RTX 4090):** Official FP8 on vLLM will not fit in 24 GB VRAM. If constrained to a single 24 GB card, either use an **INT4/W4A16** quant (~21.8 GB excluding N-gram table) with a conservative context cap (`--max-model-len 32768`), or swap vLLM for `llama.cpp` running Unsloth’s `UD-IQ4_XS` GGUF with SSD/RAM Engram offloading (`-ot per_layer_token_embd=CPU`).

---

## 5. Production Deployment Blueprint

### 5.1 Host OS Prerequisites (Ubuntu 24.04 LTS)

```bash
# 1. Required for Elasticsearch (default RAGFlow document engine)
sudo sysctl -w vm.max_map_count=262144
echo "vm.max_map_count=262144" | sudo tee -a /etc/sysctl.conf

# 2. Ensure sufficient locked/pinned memory for vLLM's 20.5 GB host N-gram table
# (Set memlock: -1 inside docker-compose ulimits as shown below)

# 3. Verify prerequisites
# - Docker >= 24.0.0 & Docker Compose >= v2.26.1
# - NVIDIA Driver >= 580 (CUDA 13.x for Blackwell/vLLM qwen4 image) + nvidia-container-toolkit
#   OR ROCm stack for AMD MI350X/MI355X
```

### 5.2 Shared Docker Network
Create a unified internal network so RAGFlow, vLLM, and SearXNG communicate over private container DNS without exposing model or search ports to the LAN/Internet:

```bash
docker network create ai-net
```

### 5.3 Component A: vLLM Serving `Qwen4-35B-A3B`

Below is the production Docker Compose file based on the Day-0 vLLM recipe (tuned for a **single NVIDIA Blackwell/Hopper 80–96 GB GPU**; inline comments note adjustments for Ada/Ampere or 2× GPUs):

```yaml
# /opt/ai-stack/vllm/docker-compose.yml
services:
  vllm:
    image: vllm/vllm-openai:qwen4
    container_name: vllm-qwen4
    restart: unless-stopped
    ipc: host
    shm_size: "32g"
    ulimits:
      memlock: -1
      stack: 67108864
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HF_TOKEN:-}
      - VLLM_USE_RUST_FRONTEND=1
      # Uncomment on DGX Spark (GB10) to avoid cold-start timeout:
      # - VLLM_ENGINE_READY_TIMEOUT_S=1800
    volumes:
      - /data/hf-cache:/root/.cache/huggingface
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1 # Set to 2 if using --tensor-parallel-size 2
              capabilities: [gpu]
    command: >
      Qwen/Qwen4-35B-A3B-FP8
      --served-model-name qwen4-35b-a3b
      --host 0.0.0.0
      --port 8000
      --api-key ${VLLM_API_KEY}
      --trust-remote-code
      --enable-prefix-caching
      --tensor-parallel-size 1
      --max-model-len 262144
      --gpu-memory-utilization 0.85
      --max-num-seqs 32
      --disable-flashinfer-autotune
      --kv-cache-dtype nvfp4
      --attention-config.indexer_kv_dtype fp8
      --enable-auto-tool-choice
      --tool-call-parser qwen4
      --reasoning-parser qwen4
      --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
    networks:
      - ai-net

networks:
  ai-net:
    external: true
```

**Hardware-Specific Tuning Notes:**
* **Full 1M Context:** Change `--max-model-len 262144` to `auto` (1,048,576) if dedicated GPU VRAM is ≥80 GB.
* **Older NVIDIA GPUs (Ampere/Ada without native NVFP4):** Replace `--kv-cache-dtype nvfp4` with `--kv-cache-dtype fp8` (Ada) or `auto` (Ampere), and remove `--disable-flashinfer-autotune` if unsupported.
* **Co-locating TEI Embeddings on the same GPU:** Lower `--gpu-memory-utilization` to `0.75–0.80` to leave 4–8 GB headroom for embedding/reranking models.
* **AMD Instinct MI350X/MI355X:** Use `vllm/vllm-openai-rocm:qwen4` with `VLLM_ROCM_USE_AITER=1`, `--monokernel`, and MXFP4 routed expert quantization as published in the Day-0 AMD recipe.
* **Critical Flags Never to Omit:** `--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`. Omitting these causes Qwen4 to output tool calls and `<think>` blocks as raw text, breaking RAGFlow’s agent loop.

---

### 5.4 Component B: SearXNG (Private JSON API Mode)

**1. Configuration (`/opt/ai-stack/searxng/config/settings.yml`):**
```yaml
use_default_settings: true

general:
  instance_name: "Internal AI Metasearch"
  enable_metrics: false

search:
  safe_search: 0
  autocomplete: ""
  default_lang: "en"
  # CRITICAL: 'json' MUST be listed or RAGFlow receives 403 Forbidden
  formats:
    - html
    - json

server:
  # Generate with: openssl rand -hex 32
  secret_key: "REPLACE_WITH_64_CHAR_RANDOM_HEX"
  limiter: false          # Safe ONLY because SearXNG is NOT exposed publicly
  public_instance: false
  image_proxy: false
  method: "GET"

valkey:
  url: valkey://searxng-valkey:6379/0

# Optional: disable noisy/CAPTCHA-prone engines and prioritize reliable ones
engines:
  - name: duckduckgo
    disabled: false
  - name: brave
    disabled: false
  - name: wikipedia
    disabled: false
  - name: arxiv
    disabled: false
  - name: github
    disabled: false
```

**2. Compose File (`/opt/ai-stack/searxng/docker-compose.yml`):**
```yaml
services:
  searxng-valkey:
    image: valkey/valkey:8-alpine
    container_name: searxng-valkey
    restart: unless-stopped
    command: valkey-server --save 30 1 --loglevel warning
    volumes:
      - valkey-data:/data
    networks:
      - ai-net

  searxng:
    image: docker.io/searxng/searxng:latest
    container_name: searxng
    restart: unless-stopped
    volumes:
      - ./config:/etc/searxng:rw
      - ./cache:/var/cache/searxng:rw
    environment:
      - SEARXNG_BASE_URL=http://searxng:8080/
    cap_drop:
      - ALL
    cap_add:
      - CHOWN
      - SETGID
      - SETUID
    networks:
      - ai-net

volumes:
  valkey-data:

networks:
  ai-net:
    external: true
```

**3. Smoke Test (from inside `ai-net`):**
```bash
docker run --rm --network ai-net curlimages/curl -s \
  "http://searxng:8080/search?q=vllm+qwen4&format=json" | head -c 500
```
Verify HTTP `200 OK` and valid JSON containing `results[]`.

---

### 5.5 Component C: RAGFlow 1.0 + Local TEI Embeddings

**1. Clone & Configure RAGFlow 1.0:**
```bash
git clone https://github.com/infiniflow/ragflow.git /opt/ai-stack/ragflow
cd /opt/ai-stack/ragflow
git checkout v1.0.0
cd docker
```

**2. Harden `docker/.env` before first boot:**
* Change `ADMIN_DEFAULT_PASSWORD` (default is `admin`) and database passwords (MySQL/MinIO/Elasticsearch).
* Set `RAGFLOW_CONNECTOR_KEY=$(openssl rand -base64 32)` so external data-source credentials are encrypted at rest.
* Optional resource saver: Set `DOC_ENGINE=infinity` if you want lower RAM overhead than Elasticsearch.
* Configure local TEI embeddings (e.g., `TEI_MODEL=BAAI/bge-m3`).
* Attach RAGFlow’s main service (`ragflow`) to the external `ai-net` network in a `docker-compose.override.yml`:

```yaml
# /opt/ai-stack/ragflow/docker/docker-compose.override.yml
services:
  ragflow:
    networks:
      - ragflow
      - ai-net

networks:
  ai-net:
    external: true
```

**3. Launch RAGFlow 1.0 (with local TEI profile):**
```bash
# Use --profile tei-gpu if sharing GPU, or --profile tei-cpu if reserving 100% GPU for vLLM
docker compose --profile tei-gpu up -d
```

**4. Wiring Inside RAGFlow Web UI:**
1. **Add Chat & Vision Model (vLLM):**
   * Navigate to **Model Providers → OpenAI-API-Compatible → Add Model**.
   * **Model Type:** Add once as `chat` and once as `image2text` (VLM) using the same endpoint!
   * **Model Name:** `qwen4-35b-a3b`
   * **Base URL:** `http://vllm-qwen4:8000/v1`
   * **API Key:** `${VLLM_API_KEY}`
   * **Max Tokens:** `262144` (or match `--max-model-len`)
2. **Add Embedding & Rerank Models:**
   * Point RAGFlow to the local TEI service (`http://tei-gpu:6380` or configured `TEI_PORT`) or a lightweight local reranker container.
3. **Wire SearXNG into an Agent Workflow:**
   * Open **Agent → Create Agent** (or Hybrid Research template).
   * Add the built-in **SearXNG** tool component.
   * **SearXNG Base URL:** `http://searxng:8080`
   * **Max Results:** `6–10`
   * *SSRF Security Check Note:* RAGFlow’s SearXNG tool runs system security checks against private/internal URLs. Ensure internal allowlisting (via RAGFlow’s environment/config for private network tool targets) permits `searxng:8080`.

---

## 6. Agentic Tuning & Qwen4 Optimization Playbook

Running `Qwen4-35B-A3B` in an agentic RAG pipeline behaves differently than dense legacy models. Apply these optimizations:

1. **Reasoning Effort Discipline:**
   * Qwen4 supports adjustable reasoning effort (`low`, `high`, `xhigh`).
   * **Rule of thumb:** Configure RAGFlow’s iterative tool-calling/retrieval agents at **`low` or `high`**, **never `xhigh`** by default. `xhigh` burns huge thinking token budgets on intermediate search/decision turns with minimal accuracy gain; reserve it only for final complex synthesis or coding tasks.
2. **Multi-Turn `preserve_thinking`:**
   * `preserve_thinking` carries reasoning traces across turns by default. In long RAG + Web sessions, disable it for conversational chat bots to prevent unnecessary KV cache bloat, while keeping it enabled inside single-task multi-step agent loops.
3. **Prefix Caching Synergy (`--enable-prefix-caching`):**
   * RAGFlow re-sends identical system prompts, tool schemas (SearXNG + Knowledge Base definitions), and retrieved document chunks across multi-turn chats. vLLM’s prefix caching caches both QSA KV blocks and Gated DeltaNet recurrent states, slashing Time-To-First-Token (TTFT) on follow-up questions.
4. **Leveraging Vision in RAG:**
   * When ingesting PDFs containing financial charts, architectural schematics, or scanned tables, pair RAGFlow’s **DeepDoc** layout extractor with `qwen4-35b-a3b` configured as the **Image2Text / VLM** model—eliminating the need to deploy a separate OCR/VLM model server.

---

## 7. Security, Privacy & Operational Risks

| Risk Area | Threat / Failure Mode | Concrete Mitigation |
| :--- | :--- | :--- |
| **Network Exposure** | Unauthenticated access to vLLM (`:8000`) or open SearXNG proxy abuse (`:8080`) | Bind **neither** port to host `0.0.0.0`. Keep both strictly on internal `ai-net`. Expose only RAGFlow behind Nginx/Traefik + TLS + SSO (Authentik/Keycloak). |
| **OOM Crashes (Host RAM)** | Linux OOM-killer terminates vLLM or Elasticsearch because the **20.5 GB pinned N-gram table** + ES heap exceed RAM | Provision ≥64 GB RAM (128 GB ideal); cap Elasticsearch `ES_JAVA_OPTS` (e.g., `-Xms4g -Xmx4g`) or switch RAGFlow to **Infinity**. |
| **SearXNG Upstream Bans / CAPTCHAs** | Heavy agent loops trigger HTTP `429` or Google/Bing CAPTCHAs, returning empty results to RAGFlow | Enable **Valkey caching**; cap agent max search iterations in RAGFlow (e.g., 3 calls/query); diversify engines (DuckDuckGo, Brave, Wikipedia, arXiv); for high-volume enterprise teams, route SearXNG outbound traffic through rotating proxy pools. |
| **Prompt Injection via Web Search** | Malicious webpage returned by SearXNG injects instructions into the agent context | Never give the web-connected RAGFlow agent destructive write/SQL/email tools without a human-in-the-loop approval step; sandbox any code execution with **gVisor**. |
| **Cold Start Timeouts** | Loading 56B total weights + registering N-gram pinned tables exceeds default startup checks (common on DGX Spark / slow disks) | Store checkpoints on fast local NVMe; set `VLLM_ENGINE_READY_TIMEOUT_S=1800` if needed. |

