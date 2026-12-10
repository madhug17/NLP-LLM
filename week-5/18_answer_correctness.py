# it will say how correct is you generated answer by LLM 
relevance = [1, 0, 1, 1]

precision_sum = 0
relevant_count = 0

for rank, is_relevant in enumerate(relevance, start=1):

    if is_relevant == 1:
        relevant_count += 1

        precision_at_rank = relevant_count / rank

        precision_sum += precision_at_rank

        print(
            f"Rank: {rank}, "
            f"Precision@Rank: {precision_at_rank:.4f}"
        )

if relevant_count > 0:
    context_precision = precision_sum / relevant_count
else:
    context_precision = 0

print("\nContext Precision:", round(context_precision, 4))
