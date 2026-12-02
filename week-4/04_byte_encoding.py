words = [
    "cat",
    "playing",
    "こんにちは",
    "😊",
    "namaste"
]
for word in words:
    print("\nOriginal:", word)
    byte_values = word.encode("utf-8")
    print("Bytes:", list(byte_values))
    decode = byte_values.decode("utf-8")
    print("Decoded:", decode)
