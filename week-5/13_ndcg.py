# NDCG means Normalize Discounted Cumulative Gain
import math
relevance = [3, 2, 0, 1]
k = len(relevance)
dcg = 0
for rank,score in enumerate(relevance,start=1):
    dcg+= score/math.log2(rank+1)
print("DCG:", round(dcg, 4))
ideal_relevance = sorted(
    relevance,reverse=True
)
idcg = 0
for rank, score in enumerate(ideal_relevance[:k], start=1):
    idcg += score /math.log2(rank+1)
print("IDCG:", round(idcg, 4))
ndcg = dcg / idcg if idcg > 0 else 0
print("NDCG:", round(ndcg, 4))

# if NBCG is near to 1 then good if exactly 1 then very next if 0 then worse rankinig 
