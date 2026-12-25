             User Question
                   |
             Router (Gemini)
                   |
       +-----------+-----------+
       |           |           |
   Retrieval   Calculator    General
       |           |           |
   ChromaDB      Python      Gemini
       |
   Local Mini-GPT
       |
   Answer Verification
       |
   Good Answer?
     /       \
   Yes        No
    |          |
    |      Gemini Fallback
    |          |
    +----------+
         |
    Final Answer
         |
    Chat Memory

File	Purpose
01_local_ramayana.py	Local Mini-GPT
23_router_agent.py	Route selection and tools
22_multi_agent_system.py	Critic and revision
24_agent_evaluation.py	Evaluation
chroma_db	Document retrieval