# 🍎 FruitSense AI

An AI-powered fruit quality assessment system that uses Computer Vision, Large Language Models (Google Gemini), and Retrieval-Augmented Generation (RAG) to analyze fruits, predict shelf life, and generate intelligent reports.

---

# Features

- 🍎 Fruit Detection
- ⭐ Quality Assessment
- 🥬 Freshness Analysis
- ⏳ Shelf-Life Prediction
- 💰 Selling & Storage Recommendations
- 🤖 Google Gemini AI Integration
- 📚 RAG Knowledge Base
- 📄 AI Report Generation
- ⚡ FastAPI REST API
- 📊 Swagger API Documentation

---

# Project Structure

```
FruitSenseAI/
│
├── app/
│   ├── agents/
│   ├── api/
│   ├── database/
│   ├── llm/
│   ├── models/
│   ├── orchestrator/
│   ├── rag/
│   ├── schemas/
│   ├── services/
│   └── utils/
│
├── config/
├── tests/
├── requirements.txt
├── run.py
└── README.md
```

---

# Tech Stack

- Python 3.10+
- FastAPI
- Pydantic
- Google Gemini API
- OpenCV
- NumPy
- ChromaDB
- LangChain
- Loguru
- Uvicorn

---

# Installation

Clone the repository

```bash
git clone <repository-url>
cd FruitSenseAI
```

Create virtual environment

```bash
python -m venv venv
```

Activate environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file.

Example

```env
GEMINI_API_KEY=YOUR_API_KEY
CHROMA_DB_PATH=app/rag/chroma_db
MODEL_PATH=app/models
LOG_LEVEL=INFO
```

---

# Run the Project

```bash
uvicorn app.main:app --reload
```

or

```bash
python run.py
```

---

# API Documentation

After starting the server

```
http://127.0.0.1:8000/docs
```

---

# Workflow

```
Input Image
      │
      ▼
Fruit Detection
      │
      ▼
Quality Assessment
      │
      ▼
Shelf Life Prediction
      │
      ▼
Gemini AI Analysis
      │
      ▼
RAG Knowledge Retrieval
      │
      ▼
Recommendations
      │
      ▼
Report Generation
```

---

# Future Improvements

- Mobile Application
- Multi-language Support
- OCR for Fruit Labels
- Batch Image Processing
- Cloud Deployment
- Real-time Video Analysis

---

# Author

Developed as an AI-powered fruit quality analysis platform using Computer Vision, FastAPI, and Google Gemini AI.