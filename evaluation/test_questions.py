"""
Simple evaluation script for the RAG system.

This script:
- Loads example questions
- Runs them through the RAG pipeline
- Prints the answer and retrieved sources
- Includes a field for manual evaluation (correct / partial / incorrect)
"""

from pathlib import Path
from typing import List, Dict

from app.rag_pipeline import generate_answer


EXAMPLE_QUESTIONS: List[str] = [
    "What is the main topic discussed in the documents?",
    "Summarize the key points from the introduction.",
    "What definitions are provided in the text?",
    "Which sections describe the methodology?",
    "What conclusions are drawn from the results?",
    "Are there any limitations mentioned in the documents?",
    "What recommendations or future work are suggested?",
    "Which entities or people are most frequently mentioned?",
    "What important dates or timelines are referenced?",
    "Provide a high-level summary of all uploaded documents.",
]


def run_evaluation() -> List[Dict]:
    """
    Run all example questions through the RAG pipeline.

    Returns a list of dictionaries containing:
        - question
        - answer
        - sources
        - manual_evaluation (to be filled: correct / partial / incorrect)
    """
    results: List[Dict] = []
    for q in EXAMPLE_QUESTIONS:
        print(f"=== Question ===\n{q}\n")
        result = generate_answer(question=q, top_k=3, use_hybrid=True)
        answer = result["answer"]
        sources = result["sources"]

        print("Answer:")
        print(answer)
        print("\nSources:")
        for s in sources:
            print(
                f"- File: {s.get('filename', 'unknown')}, "
                f"Page: {s.get('page_number', '?')}, "
                f"Chunk: {s.get('chunk_id', '?')}"
            )
        print("\nManual evaluation: (set to correct / partial / incorrect)")

        eval_note = "not_evaluated"

        results.append(
            {
                "question": q,
                "answer": answer,
                "sources": sources,
                "manual_evaluation": eval_note,
            }
        )
        print("-" * 80)

    return results


if __name__ == "__main__":
    run_evaluation()

