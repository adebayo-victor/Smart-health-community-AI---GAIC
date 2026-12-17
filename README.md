# SMARTHEALTH COMMUNITIES PROJECT
## README AND PROJECT OVERVIEW

**SmartHealth Communities: Offline-First, Multilingual Clinical Triage Assistant**

### 1. Project Summary
SmartHealth Communities (Prototype v2: https://smart-health-prototype-2.vercel.app/) is an offline-first, voice-accessible clinical triage and community referral assistant built to bridge rural and peri-urban Nigerian households with Primary Healthcare Centres (PHCs). Developed through a grassroots collaboration between the Women Genital and Fertility Health Foundation (WOGAFH) and Code for Africa, the tool equips Community Health Extension Workers (CHEWs) and Traditional Birth Attendants (TBAs) with native Hausa and Nigerian Pidgin speech intake, guideline-grounded clinical risk stratification, and closed-loop digital referral tracking.

### 2. Core Problem Addressed
* **Linguistic & Literacy Exclusion:** Standard clinical tools rely on written English, creating barriers for Hausa- and Pidgin-speaking patients and low-literacy traditional birth attendants.
* **Intermittent-Connectivity Field Conditions:** Doorstep home visits occur in rural wards with poor or absent cellular data. The system is designed with an offline-first architecture, caching data locally and utilizing edge-compatible AI models to function where cloud-only apps fail, with automatic store-and-forward synchronization when connectivity returns.
* **Fragmented Referral Pathways:** Delayed recognition of maternal, reproductive, and pediatric danger signs combined with lost paper referrals leads to preventable morbidity and mortality.

### 3. Key Features & Capabilities

| Module | Functionality | Primary User Group |
| :--- | :--- | :--- |
| **Spoken Consent & Secure Intake** | Mandatory spoken informed-consent playback and secure audio capture. Data is cached locally if connectivity is lost, and syncs automatically when a connection is restored. | Patients & All Field Workers |
| **Multimodal Symptom Intake** | Conversational Hausa & Nigerian Pidgin voice input. Supports local edge-AI models (Wav2Vec2/MMS) for offline STT/TTS, with cloud fallback when connected. | CHEWs & TBAs |
| **3-Tier Clinical Triage** | Guideline-grounded (Nigerian STG) stratification into Green (Home Care), Yellow (24h PHC Visit), and Red (Emergency), backed by a deterministic 2-layer AI safety gate. Uses local keyword/BM25 fallback if cloud LLM is unreachable. | CHEWs & PHC Nurses |
| **Human-in-the-Loop Override** | Allows frontline health workers to confirm or override AI triage recommendations, with full audit logging in the encounter record. | CHEWs & Clinicians |
| **Closed-Loop QR/SMS Pass** | Generates scannable, time-bound referral passes for PHC reception and tracks arrival/fulfillment status back to the originating worker. | CHEWs, TBAs & PHC OICs |

### 4. Documentation Index
This folder contains eleven standalone, formatted Word documents covering the complete technical, clinical, governance, and deployment specifications of the SmartHealth Communities system.


### 5. Technology Stack & Tools Used

**Orchestrator & User Management (Prototype v2)**
* **Backend:** Python 3, Flask, SQLAlchemy (ORM)
* **Database:** SQLite (local/offline-first), PostgreSQL (production)
* **Frontend:** HTML5, CSS3, Vanilla JavaScript, Progressive Web App (PWA) with Service Workers for offline caching and background sync
* **Cloud APIs (High-Connectivity Path):** LiteLLM Gateway (Qwen3, DeepSeek V3), OpenAI Whisper (via Groq)

**AI Inference Engine (Edge/Server AI Pipeline)**
* **Core Framework:** Python 3.10, PyTorch, SentenceTransformers, Hugging Face Transformers
* **Architecture:** Staged Event-Driven Architecture (SEDA) with asynchronous in-memory queues (`asyncio`) for high-throughput batch processing
* **Deployment:** Docker (DevContainer), CUDA-enabled GPU acceleration (with CPU fallback)

**Core AI/ML Models (100% Open Source)**

| Pipeline Stage | Prototype v2 (Cloud/High-Connectivity) | AI Server (Edge/Offline-First) |
| :--- | :--- | :--- |
| **Speech-to-Text (STT)** | OpenAI Whisper (`whisper-large-v3`) - *Apache 2.0* | Meta MMS-LID-126 + Wav2Vec2 (MMS-1B) - *MIT* |
| **Machine Translation** | Qwen3 235B - *Apache 2.0* | Meta NLLB-200-distilled-600M - *MIT/CC-BY-NC* |
| **Clinical Reasoning (LLM)** | DeepSeek V3.2 - *MIT* | Meta Llama 3 8B / Phi-3 Mini - *Llama 3 / MIT* |
| **Knowledge Retrieval (RAG)** | Local BM25 search over `nigeria_clinical_guidelines_2022.json` | BAAI/bge-m3 Embeddings - *MIT* |
| **Safety & Triage Gate** | Deterministic keyword matching + LLM guardrails | DistilBERT (Zero-Shot Classification) - *Apache 2.0* |
| **Text-to-Speech (TTS)** | gTTS (Google Text-to-Speech) | Meta MMS-TTS VITS - *CC-BY-NC/MIT* |

**Open Source & Model-Agnostic Design:**
* **Full Open Source Stack:** All core AI models are open source, ensuring no vendor lock-in and full transparency for clinical auditing.
* **LiteLLM Gateway Integration:** The system uses LiteLLM as a unified interface, allowing seamless swapping between cloud-hosted open-source models (DeepSeek, Qwen) and local edge models (Llama 3, Phi-3) without code changes.
* **Community-Driven:** Built entirely on community-maintained Hugging Face models, enabling continuous improvement and localization by the African AI research community.
