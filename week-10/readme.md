# Week 10 – Document Intelligence with RAG

## Overview

This week focuses on building an advanced Document Intelligence Agent using Retrieval-Augmented Generation (RAG).

The system extracts information from PDF documents, stores chunks in a vector database, retrieves relevant information, generates grounded answers, verifies responses, and optimizes latency and token consumption.

The Ramayana PDF is used as the primary document for this project.

---

## 1. Topics Covered

### PDF Processing
- PDF text extraction using PyMuPDF
- Structured document extraction
- Page-wise text extraction
- Table detection and extraction
- Metadata extraction
- Metadata-aware chunking

### Advanced RAG
- Document embedding
- Vector database storage using ChromaDB
- Similarity-based retrieval
- Dynamic retrieval
- Similarity threshold filtering
- Dynamic Top-K selection
- Citation-based generation

### Hallucination Reduction
- Grounded answer generation
- Context-based verification
- Answer faithfulness checking
- Supported and unsupported answer detection
- Evidence-based responses

### RAG Evaluation
- Retrieval evaluation
- Answer correctness
- Faithfulness evaluation
- Retrieval quality analysis
- Latency measurement

### Performance Optimization
- Token usage tracking
- API call monitoring
- Response caching
- Latency optimization
- API retry mechanism
- Exponential backoff

### Document Intelligence Agent
- Automatic task routing
- Specialized task processing
- Question answering
- Summarization
- Information extraction
- Entity comparison
- Response verification

---

## 2. Project Folder Structure

```text
week-10/
│
├── documents/
│   └── ramayana.pdf
│
├── chroma_db/
│
├── 01_pdf_extraction.py
├── 02_structured_extraction.py
├── 03_table_extraction.py
├── 04_metadata_chunking.py
│
├── ...
│
├── 10_hallucination_detection.py
├── 11_...
├── 12_dynamic_retrieval.py
├── 13_dynamic_rag.py
├── 14_rag_evaluation.py
├── 15_token_tracking.py
├── 16_latency_optimization.py
├── 17_final_document_intelligence_agent.py
│
└── README.md
```

---

## 3. Document Processing Pipeline

```text
PDF Document
     ↓
Text Extraction
     ↓
Structured Extraction
     ↓
Metadata Extraction
     ↓
Metadata-Aware Chunking
     ↓
Embedding Generation
     ↓
ChromaDB Vector Database
     ↓
User Question
     ↓
Dynamic Retrieval
     ↓
Gemini LLM
     ↓
Answer Verification
     ↓
Final Answer with Citations
```

---

## 4. Dataset Information

| Property | Value |
|---|---|
| Document | Ramayana PDF |
| Total pages | 464 |
| Extracted pages | 462 |
| PDF extraction | PyMuPDF |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| LLM | Gemini 3.5 Flash Lite |
| Programming language | Python |

---

## 5. Important Concepts Learned

### 5.1 Metadata-Aware Chunking

Instead of storing only raw text, we store additional information alongside each chunk.

Example:

```python
{
    "source": "ramayana.pdf",
    "page_number": 236,
    "chunk_id": 105
}
```

Benefits:

- Source identification
- Page-level citations
- Better retrieval filtering
- Improved answer traceability

### 5.2 Citation-Based RAG

The generated answer includes the original document source and page number.

Example:

```text
Question: Who is Rama's father?

Answer: Rama's father is King Dasharatha.

Source: ramayana.pdf
Page: 236
```

Benefits:

- Improved transparency
- Easy answer verification
- Reduced unsupported responses
- Better user trust

### 5.3 Dynamic Retrieval

Traditional RAG retrieves a fixed number of chunks.

Dynamic RAG selects relevant chunks based on similarity scores and filtering criteria.

```text
User Question
      ↓
Retrieve Candidate Chunks
      ↓
Calculate Similarity Scores
      ↓
Apply Threshold
      ↓
Select Relevant Chunks
      ↓
Generate Answer
```

Example:

| Chunk | Similarity | Accepted |
|---|---:|---|
| Chunk 1 | 0.89 | Yes |
| Chunk 2 | 0.82 | Yes |
| Chunk 3 | 0.75 | Yes |
| Chunk 4 | 0.42 | No |
| Chunk 5 | 0.21 | No |

Benefits:

- Reduces irrelevant context
- Reduces token consumption
- Improves answer quality
- Reduces unnecessary processing

### 5.4 Hallucination Detection

We implemented a verification mechanism to check whether the generated answer is supported by the retrieved document context.

```text
Retrieved Context
       ↓
Generate Answer
       ↓
Verify Answer
       ↓
   Supported?
    /      \
  Yes       No
   ↓         ↓
Return    Reject
Answer    Answer
```

Verification verdicts:

| Verdict | Meaning |
|---|---|
| SUPPORTED | Answer is supported by retrieved context |
| UNSUPPORTED | Answer contains unsupported information |
| UNKNOWN | Verification is inconclusive |

Important: A supported verdict does not guarantee absolute factual correctness. It indicates that the verifier found support in the retrieved context.

### 5.5 Token Tracking

We implemented token usage monitoring to understand the cost and efficiency of LLM operations.

Tracked information:

- Input tokens
- Output tokens
- Total tokens
- API calls
- Task-wise token consumption

Example:

```text
--- Token Usage Report ---

Generation:
Input Tokens: 2500
Output Tokens: 150

Verification:
Input Tokens: 1800
Output Tokens: 50

Total Tokens: 4500
```

### 5.6 Response Caching

Previously verified answers can be reused without calling the Gemini API again.

```text
User Question
      ↓
Check Cache
   /       \
 Hit       Miss
  ↓          ↓
Return     Retrieve
Cached     Generate
Answer     Verify
              ↓
           Save Cache
```

Benefits:

- Lower latency
- Reduced API calls
- Reduced token consumption
- Faster repeated responses

### 5.7 API Retry Mechanism

Implemented retry handling for temporary API failures.

Handled HTTP status codes:

- 429 – Too Many Requests
- 500 – Internal Server Error
- 502 – Bad Gateway
- 503 – Service Unavailable
- 504 – Gateway Timeout

Exponential backoff example:

```text
Attempt 1 → Failed
Wait 1 second

Attempt 2 → Failed
Wait 2 seconds

Attempt 3 → Retry
```

This improves reliability when the LLM API experiences temporary failures.

---

## 6. Final Document Intelligence Agent

File:

```text
17_final_document_intelligence_agent.py
```

The final agent automatically identifies the user's task and processes it using the appropriate workflow.

### Supported Tasks

| Task | Purpose | Example |
|---|---|---|
| QA | Answer factual questions | Who is Rama's father? |
| SUMMARY | Summarize a topic | Summarize Rama's exile |
| EXTRACT | Extract structured information | Extract Rama's brothers |
| COMPARE | Compare entities | Compare Rama and Ravana |

### Agent Architecture

```text
User Request
      ↓
Check Response Cache
      ↓
Task Router
      ↓
 ┌────┼──────┬────────┐
 QA  SUMMARY EXTRACT COMPARE
  │     │       │       │
  └─────┴───────┴───────┘
              ↓
       Dynamic Retrieval
              ↓
       Answer Generation
              ↓
       Answer Verification
              ↓
       Final Response
              ↓
       Performance Report
```

### Agent Features

- Automatic task classification
- Dynamic document retrieval
- Source and page citations
- Context-grounded generation
- Hallucination verification
- QA response caching
- Token usage monitoring
- Latency tracking
- API retry handling

---

## 7. Performance Testing

### Latency Optimization

| Operation | Observed Latency |
|---|---:|
| First uncached query | 4.41 seconds |
| Repeated cached query | 0.0001 seconds |

### Cache Performance

| Property | Without Cache | With Cache |
|---|---|---|
| Gemini API calls | Required | 0 |
| Token consumption | Yes | 0 |
| Retrieval required | Yes | No |
| Response speed | Slower | Almost instant |

### Final Agent Test Results

| Task | Latency | Tokens | API Calls |
|---|---:|---:|---:|
| QA | 11.03s | 5,334 | 2 |
| SUMMARY | 11.00s | 6,407 | 3 |
| EXTRACT | 4.43s | 91 | 1 |
| COMPARE | 7.68s | 2,072 | 3 |

### Observations

- QA successfully generated a cited answer.
- SUMMARY successfully generated a verified summary.
- COMPARE successfully generated a verified comparison.
- EXTRACT routing worked, but similarity threshold filtering rejected all retrieved chunks in the tested query.
- Response caching significantly reduced repeated-query latency.

---

## 8. Challenges Faced

### Challenge 1: PDF Table Extraction

Problem:

No tables were detected in the Ramayana PDF.

Learning:

Table extraction depends on the document's actual layout. Not every PDF contains detectable tables.

### Challenge 2: Hallucination

Problem:

The LLM could generate answers not fully supported by the retrieved context.

Solution:

Implemented an independent answer verification step.

### Challenge 3: Irrelevant Chunk Retrieval

Problem:

Fixed retrieval could include irrelevant chunks.

Solution:

Implemented similarity-based filtering and dynamic retrieval.

### Challenge 4: High Token Consumption

Problem:

Sending large amounts of document context increases token usage.

Solution:

Implemented context filtering and token tracking.

### Challenge 5: High Latency

Problem:

Repeated LLM calls increased response time.

Solution:

Implemented response caching and latency monitoring.

### Challenge 6: API Failures

Problem:

Gemini occasionally returned temporary service errors.

Solution:

Implemented retry logic with exponential backoff.

### Challenge 7: Task-Specific Retrieval

Problem:

A single similarity threshold did not work equally well for QA, SUMMARY, EXTRACT, and COMPARE.

Future improvement:

- Task-specific similarity thresholds
- Broader retrieval for summarization
- Evidence-based extraction
- Separate retrieval for compared entities

---

## 9. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| PyMuPDF | PDF extraction |
| ChromaDB | Vector database |
| Sentence Transformers | Embedding generation |
| MiniLM | Semantic embeddings |
| Gemini API | Answer generation and verification |
| JSON | Structured task routing |
| Time module | Latency measurement |
| Pathlib | File path management |
| Importlib | Dynamic module loading |

---

## 10. How to Run the Project

### Step 1: Navigate to Week 10

```powershell
cd week-10
```

### Step 2: Install Dependencies

```powershell
pip install pymupdf chromadb sentence-transformers google-genai
```

### Step 3: Set Gemini API Key

```powershell
$env:GEMINI_API_KEY="your_api_key"
```

### Step 4: Run the Final Agent

```powershell
python 17_final_document_intelligence_agent.py
```

### Step 5: Enter Requests

```text
Who is Rama's father?

Summarize Rama's exile.

Extract the names of Rama's brothers.

Compare Rama and Ravana.

exit
```

---

## 11. Week 10 Learning Outcomes

- [x] PDF text extraction
- [x] Structured document extraction
- [x] Table detection
- [x] Metadata-aware chunking
- [x] Vector database integration
- [x] Citation-based RAG
- [x] Hallucination detection
- [x] Dynamic retrieval
- [x] RAG evaluation
- [x] Token usage tracking
- [x] Latency optimization
- [x] Response caching
- [x] API retry handling
- [x] Automatic task routing
- [x] Document summarization
- [x] Information extraction implementation
- [x] Entity comparison
- [x] Final Document Intelligence Agent
- [ ] Task-specific retrieval optimization

---

## 12. Key Takeaways

- RAG quality depends heavily on retrieval quality.
- Metadata enables accurate source citations.
- Answer verification helps reduce hallucinations.
- More retrieved chunks do not necessarily improve accuracy.
- Similarity thresholds must be tuned for different tasks.
- Token tracking helps measure LLM efficiency.
- Caching reduces repeated API calls and latency.
- Task routing enables a single agent to handle multiple document-processing operations.

---

## 13. Final Project

**Project Name:** Advanced Document Intelligence Agent

**Objective:** Build an intelligent document-processing system capable of answering questions, summarizing documents, extracting information, comparing entities, generating citations, and verifying answers using RAG.

**Final File:**

```text
17_final_document_intelligence_agent.py
```

---

## 14. Week 10 Status

**Core implementation: Completed**

**Final improvement pending:** Task-aware dynamic retrieval for reliable information extraction.

The Week 10 project establishes the foundation for more advanced, production-oriented document intelligence systems.