
from src.backend.app.rag_engine import answer_sop_question

question = "What should operations staff do when an order is delayed?"

print("\nQUESTION:")
print(question)

print("\nGENERATING ANSWER...\n")

result = answer_sop_question(question)

print("ANSWER:")
print(result["answer"])

print("\nRETRIEVED SOP SOURCES:")
for source in result["sources"]:
    print(
        f"- {source['document_id']} | "
        f"{source['title']} | "
        f"{source['section']} | "
        f"Distance: {source['distance']:.4f}"
    )
