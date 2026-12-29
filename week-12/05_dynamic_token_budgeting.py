"""
Question + History + Retrieved Chunks
                 ↓
           Count Tokens
                 ↓
         Calculate Budget
                 ↓
      Select Important Context
                 ↓
       Remove Excess Context
                 ↓
         Send to Gemini

context means the information we give the LLM to help it answer the current question.
For example, in our Ramayana RAG project:
User question:
Who is Rama's father?

Retrieved document chunk:
King Dasharatha was the father of Rama.

We send both to Gemini.
- Question: What the user wants to know.
- Context: The information Gemini uses to answer.
- Answer: Rama's father is King Dasharatha.

our pipe line 
       User Question
             ↓
     Retrieve Documents
             ↓
      Cross-Encoder
        Reranking
             ↓
      Dynamic Budgeter
             ↓
    Count Available Tokens
             ↓
    Reserve Answer Tokens
             ↓
  Select Relevant Document Chunks
             ↓
       Build Context
             ↓
           Gemini
             ↓
       Final Answer
"""

