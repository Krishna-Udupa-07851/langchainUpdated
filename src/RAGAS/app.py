from technest import answer, retrieve

# retrived = retrieve("Do you ship to Canada?", top_k=5)
# print(f"Retrived: {retrived}")

response, contexts = answer("such as the price of a TV")
for number, chunk in enumerate(contexts, 1):
    print(f"chunk {number}: {chunk[:70]}...")
print()
print(response)