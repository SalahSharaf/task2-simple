"""Day 2 Retrieval Optimization - Main Execution Script."""
import csv
import re
from pathlib import Path
import config
from ingest import rebuild_index, chunk_documents, get_embedding_function
from query import retrieve
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")


def print_section(title):
    """Print a formatted section header."""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}\n")


def run_top_k_analysis(vectordb, test_question):
    """Analyze how different k values affect retrieval results."""
    print_section("1. Top-K Analysis: Trade-offs in Retrieval")
    print(f"Question: {test_question}\n")

    for k in [1, 3, 8]:
        results = retrieve(vectordb, test_question, k=k)
        print(f"--- k={k} ---")
        for i, (doc, score) in enumerate(results, 1):
            page = doc.metadata.get('page_number', 'N/A')
            content_preview = doc.page_content[:70].strip()
            print(f"  {i}. score={score:.3f}  page {page}: {content_preview}...")
        print()


def run_ablation_experiment(pages):
    """Run chunking configuration ablation experiment."""
    print_section("2. Ablation Experiment: Chunk Size & Overlap")

    test_queries = [
        "What blood pressure threshold should trigger starting medication?",
        "What are the three recommended first-line drug classes?",
        "Can nurses or pharmacists prescribe antihypertensive treatment?",
    ]

    configurations = [
        {"name": "Small (200/0)", "chunk_size": 200, "chunk_overlap": 0},
        {"name": "Balanced (400/50)", "chunk_size": 400, "chunk_overlap": 50},
        {"name": "Large (600/100)", "chunk_size": 600, "chunk_overlap": 100},
    ]

    embed_fn = get_embedding_function()
    experiment_results = []

    print(f"{'Configuration':<20} {'Chunks':<10} {'Avg Top-3 Relevance':<20}")
    print("-" * 50)

    for cfg in configurations:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=cfg["chunk_size"] * 4,
            chunk_overlap=cfg["chunk_overlap"] * 4,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        test_chunks = splitter.split_documents(pages)
        test_db = Chroma.from_documents(
            documents=test_chunks,
            embedding=embed_fn,
            collection_name=f"experiment_{cfg['chunk_size']}",
        )

        avg_score = 0
        for q in test_queries:
            results = test_db.similarity_search_with_relevance_scores(q, k=3)
            avg_score += sum(s for _, s in results) / len(results) if results else 0
        avg_score /= len(test_queries)

        n_chunks = len(test_chunks)
        experiment_results.append({
            "config": cfg["name"],
            "n_chunks": n_chunks,
            "avg_top3_score": avg_score
        })
        print(f"{cfg['name']:<20} {n_chunks:<10} {avg_score:<20.3f}")

    # Find best configuration
    best = max(experiment_results, key=lambda x: x["avg_top3_score"])
    print(f"\n✓ Best configuration: {best['config']} with avg score {best['avg_top3_score']:.3f}")
    return experiment_results


def compute_precision_at_k(vectordb, test_set_path, k=3):
    """Compute Retrieval Precision@k on test set."""
    print_section(f"3. Retrieval Precision@{k} Evaluation")

    test_set = []
    test_set_path = Path(test_set_path)

    if not test_set_path.exists():
        print(f"Warning: Test set not found at {test_set_path}")
        return []

    with open(test_set_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            test_set.append(row)

    print(f"Loaded {len(test_set)} test questions.\n")

    def page_matches_expected(retrieved_page, expected_text):
        """Check if retrieved page matches expected page."""
        m = re.search(r"Page (\d+)", expected_text)
        if not m:
            return None  # out-of-scope
        expected_page = int(m.group(1))
        return retrieved_page == expected_page

    precisions = []
    print(f"{'Question':<55} {'P@' + str(k):<8} Notes")
    print("-" * 90)

    for row in test_set:
        expected = row["Expected Source (Document / Section / Page)"]
        if "Not covered" in expected:
            print(f"{row['Question'][:53]:<55} {'N/A':<8} out-of-scope control")
            continue

        results = retrieve(vectordb, row["Question"], k=k)
        hits = sum(
            1 for doc, _ in results
            if page_matches_expected(doc.metadata.get("page_number"), expected)
        )
        precision = hits / k if k > 0 else 0
        precisions.append(precision)
        print(f"{row['Question'][:53]:<55} {precision:<8.2f}")

    print("-" * 90)
    if precisions:
        avg_precision = sum(precisions) / len(precisions)
        print(f"\nAverage Precision@{k} across {len(precisions)} questions: {avg_precision:.3f}")
        print(f"{'Coverage':<50} {len(precisions) * 100 / len(test_set):.1f}% of test set scored")
    else:
        print("No valid questions to score.")

    return precisions


def main():
    """Main execution pipeline."""
    print_section("Day 2: Retrieval Optimization")
    print("Building index from PDFs...\n")

    # Rebuild index
    vectordb, pages, chunks = rebuild_index()

    # 1. Top-K analysis
    test_question = "What is the target blood pressure for a patient with cardiovascular disease?"
    run_top_k_analysis(vectordb, test_question)

    # 2. Ablation experiment
    ablation_results = run_ablation_experiment(pages)

    # 3. Precision@K evaluation
    test_set_path = config.PROJECT_DIR / "eval_Day2_Evaluation_Test_Set.csv"
    precisions = compute_precision_at_k(vectordb, test_set_path, k=3)

    # Summary
    print_section("Day 2 Summary")
    print("✓ Top-K analysis complete - observed trade-offs between focus and coverage")
    print(f"✓ Ablation experiment: {len(ablation_results)} configurations tested")
    print(f"✓ Precision@3 evaluation: {len(precisions)} questions scored")
    if precisions:
        print(f"  Average Precision@3: {sum(precisions) / len(precisions):.3f}")
    print("\nNext: Run Day 3 for answer generation with constrained models")


if __name__ == "__main__":
    main()
