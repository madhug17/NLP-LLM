"""
User Question
      ↓
ChromaDB Retrieval
      ↓
Gemini Answer Generation
      ↓
Citation Validation  ← NEW
      ↓
Final Answer

What will we validate?
- Is the cited page among the retrieved pages?
- Is the source filename correct?
- Does the cited text actually support the answer?
The main goal is to reduce hallucinated citations and make our RAG system more reliable.
"""