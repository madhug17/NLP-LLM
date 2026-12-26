"""
What we'll implement
- Input token tracking
- Output token tracking
- Total token tracking
- Estimated API cost
- Separate tracking for each pipeline stage
- Combined usage report
"""

from collections import defaultdict
# Set current model prices in USD per 1 million tokens.
# Leave as None until you confirm the pricing.
INPUT_PRICE = None
OUTPUT_PRICE = None
usage_records = []
def track_usage(stage,response):
    usage= response.usage_metadata
    if usage is None:
        print("Token usage unavailable:", stage)
        return
    input_tokens = usage.prompt_token_count or 0
    output_tokens = usage.candidates_token_count or 0
    thinking_tokens = getattr(
        usage,"thoughts_token_count", 0
    ) or 0
    total_tokens = usage.total_token_count or 0
    usage_records.append({
        "stage": stage,
        "input": input_tokens,
        "output": output_tokens,
        "thinking": thinking_tokens,
        "total": total_tokens
    })
def reset_usage():
    usage_records.clear()
def print_usage_report():
    print("\n" + "=" * 50)
    print("TOKEN USAGE REPORT")
    print("=" * 50)
    stages = defaultdict(
        lambda : {
             "input": 0,
            "output": 0,
            "thinking": 0,
            "total": 0,
            "calls": 0
        }
    )
    for record in usage_records:
        stage = stages[record["stage"]]
        for key in ("input", "output", "thinking", "total"):
            stage[key] += record[key]
        stage["calls"] += 1 
    for name,data in stages.items():
        print(f"\nStage: {name}")
        print(f"Input Tokens: {data['input']}")
        print(f"Output Tokens: {data['output']}")
        print(f"Thinking Tokens: {data['thinking']}")
        print(f"Total Tokens: {data['total']}")
        print(f"API Calls: {data['calls']}")

    total_input = sum(r["input"] for r in usage_records)
    total_output = sum(r["output"] for r in usage_records)
    total_thinking = sum(r["thinking"] for r in usage_records)
    total_tokens = sum(r["total"] for r in usage_records)

    print("\n--- Overall Usage ---")
    print("Input Tokens:", total_input)
    print("Output Tokens:", total_output)
    print("Thinking Tokens:", total_thinking)
    print("Total Tokens:", total_tokens)
    print("Tracked API Calls:", len(usage_records))
    if INPUT_PRICE is not None and OUTPUT_PRICE is not None:
        cost = (
            total_input * INPUT_PRICE
            + (total_output + total_thinking) * OUTPUT_PRICE
        ) / 1_000_000

        print(f"Estimated Cost: ${cost:.8f}")
    else:
        print("Cost: Set model pricing to calculate.")
