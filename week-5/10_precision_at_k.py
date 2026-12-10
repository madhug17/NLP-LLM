retrieved_chunks = [
     "Rama was the prince of Ayodhya.",
    "Lakshmana was Rama's brother.",
    "The Himalayas were the abode of Himavat.",
    "Rama was the son of Dasharatha."
]
relevance = [1, 1, 0, 1]
k = 4
sum_relevance = sum(relevance)
precision = sum_relevance/k
print("Total retrieved chunks:", k)
print("Relevant chunks:", sum_relevance)
print("Precision@K:", precision)
print("Precision percentage:", precision * 100, "%")

# we are also implementing the Recall@K 
total_relevant_chunks = 5
k = 4
relevant_retrieved = sum(relevance)
recall = relevant_retrieved / total_relevant_chunks
print("Total relevant chunks:", total_relevant_chunks)
print("Relevant retrieved chunks:", relevant_retrieved)
print("Recall@K:", recall)
print("Recall percentage:", recall * 100, "%")