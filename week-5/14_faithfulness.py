context = """
Rama was the son of King Dasharatha.
Rama was the prince of Ayodhya.
"""
answer =  "Rama was the prince of Ayodhya."
claims = [
    "Rama was the prince of Ayodhya."
]
supported_claims = 0
for claim in claims:
    if claim in context:
        supported_claims+=1
faithfulness = supported_claims/len(claims)
print("Total claims:", len(claims))
print("Supported claims:", supported_claims)
print("Faithfulness:", faithfulness)

# to overcome the limitation of this we use this "google/flan-t5-base"