# MRR means Mean Reciprocal Rank
# wht it do : How high does the first relevant result appear in our retrieved results?
retrieved_chunks = [
    "Information about Hanuman",
    "Information about Dasharatha",
    "Rama was the prince of Ayodhya",
    "Information about Ravana"
]
relevance = [0, 0, 1, 0]
reciprocal_rank = 0
for rank, is_relevant in enumerate(relevance,start=1):
    if is_relevant == 1:
        reciprocal_rank = 1/rank # rank means the position of the 1 so 1/3 
        break
print("First relevant result rank:", 
      next((i for i, value in enumerate(relevance, start=1) if value == 1), "Not found"))
print("Reciprocal Rank:", reciprocal_rank)