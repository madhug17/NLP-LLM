# Context Recall
reference_claims = [
    "Dasharatha was Rama's father.",
    "Dasharatha was the king of Ayodhya.",
    "Rama was the prince of Ayodhya."
]
retrieved_context_claims = [
    "Dasharatha was Rama's father."
]
total_claims = len(reference_claims)
supported_claims = 0
for claim in reference_claims:
    if claim in retrieved_context_claims:
        supported_claims += 1
context_recall = supported_claims / total_claims
print("Total reference claims:", total_claims)
print("Supported claims:", supported_claims)
print("Context Recall:", round(context_recall, 4))
print("Context Recall percentage:", context_recall * 100, "%")
