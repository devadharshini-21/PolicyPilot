"""CLI to ingest Northstar Devices policies into Qdrant and ask questions."""

import argparse

from policypilot.chunking import load_all_chunks
from policypilot.hybrid_rag import answer_question as hybrid_answer
from policypilot.naive_rag import answer_question as naive_answer
from policypilot.reranker import answer_question as rerank_answer
from policypilot.vector_store import collection_count, index_chunks

MODES = {
    "naive": naive_answer,
    "hybrid": hybrid_answer,
    "hybrid_rerank": rerank_answer,
}


def main() -> None:
    """Parse CLI arguments, ingest if needed, and print the RAG response."""
    parser = argparse.ArgumentParser(description="PolicyPilot CLI")
    parser.add_argument("question", nargs="?", help="Customer question to ask")
    parser.add_argument(
        "--mode",
        choices=sorted(MODES),
        default="hybrid_rerank",
        help="Retrieval mode to use",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Index all policy chunks into Qdrant before answering",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the Qdrant collection during ingestion",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of policy sections to retrieve",
    )
    args = parser.parse_args()

    if args.ingest or args.recreate or collection_count() == 0:
        chunks = load_all_chunks()
        count = index_chunks(chunks, recreate=args.recreate)
        print(f"Indexed {count} policy sections into Qdrant.")

    if not args.question:
        if not (args.ingest or args.recreate):
            parser.print_help()
        return

    result = MODES[args.mode](args.question, top_k=args.top_k)
    print(f"\nAnswer [{args.mode}] ({result.latency_ms} ms):\n{result.answer}\n")
    print("Retrieved Sources:")
    for src in result.sources:
        print(
            f" - [{src['section_id']}] {src['title']} — "
            f"{src['section_title']} (score={src['score']:.4f})"
        )


if __name__ == "__main__":
    main()
