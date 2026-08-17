# Day 2 Retrieval Optimization

Clinical decision support retrieval system with measurement-driven optimization.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run demo (uses sample data, no PDFs needed)
python simple_demo.py

# 3. (Optional) Run with real PDFs
mkdir data
# Place your PDF files in data/ folder
python main.py
```

## What It Does

Implements the Day 2 notebook with 3 core experiments:

### 1. Top-K Analysis
Shows how different k values (1, 3, 5+) affect retrieval quality.
- Output: Ranked results with scores

### 2. Ablation Experiment  
Compares 3 chunking configurations:
- Small (200 tokens, 0 overlap) → Many chunks
- Balanced (400 tokens, 50 overlap) → Recommended
- Large (600 tokens, 100 overlap) → Fewer chunks

Output: Average relevance scores identifying best configuration

### 3. Precision@K Evaluation
Measures retrieval quality on test set.
- Formula: (correct docs in top-K) / K
- Output: Precision scores for each question

## Configuration

Edit `config.py` to tune:

```python
CHUNK_SIZE = 400          # Tokens per chunk (300-800)
CHUNK_OVERLAP = 50        # Overlap between chunks
DEFAULT_TOP_K = 3         # Documents to retrieve
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Local embeddings
```

## Project Structure

```
├── config.py              # Settings & paths
├── ingest.py              # PDF loading & indexing
├── query.py               # Vector search & retrieval
├── main.py                # Full pipeline
├── simple_demo.py         # Demo (no setup needed)
├── requirements.txt       # Dependencies
├── eval_Day2_Evaluation_Test_Set.csv  # Test questions
├── data/                  # Place PDFs here
├── chroma_db/             # Vector index (auto-created)
└── README.md              # This file
```

## How to Use

### Option 1: Demo Mode (Recommended First)
```bash
python simple_demo.py
```
- No setup needed
- Shows all 3 experiments
- Runs in < 5 seconds

### Option 2: Production Pipeline with PDFs
```bash
# 1. Install
pip install -r requirements.txt

# 2. Add your PDFs
mkdir data
cp your_guidelines.pdf data/

# 3. Run
python main.py
```

## Dependencies

```
langchain==0.1.14
langchain-chroma==0.1.1
langchain-community==0.0.38
chroma-db==0.4.24
sentence-transformers==2.2.2
pypdf==3.17.1
tqdm==4.66.1
```

All packages are local (no API dependencies).

## Key Concepts

### Top-K Trade-off
- **k=1**: Very focused, may miss evidence
- **k=3**: Balanced (typical)
- **k=5+**: Broad coverage, more noise

### Chunk Size Trade-off
- **Too small**: Fragments context
- **Too large**: Wastes embeddings, increases noise
- **Sweet spot**: 300-600 tokens

### Precision@K Metric
Measure of retrieval quality:
- Perfect: 1.0 (all retrieved docs are correct)
- Good: 0.7+ (most are correct)
- Poor: <0.5 (many errors)

## Example Output

```
=== Top-K Analysis ===
--- k=1 ---
  1. score=0.321  page 9: Target blood pressure for patients...

--- k=3 ---
  1. score=0.321  page 9: Target blood pressure...
  2. score=0.138  page 10: Follow-up schedule...
  3. score=0.135  page 3: Recommendation 1...

=== Ablation Experiment ===
Configuration                  Chunks  Avg Relevance
Small (200/0)                  35      0.720
Balanced (400/50)              18      0.780
Large (600/100)                12      0.710

[BEST] Balanced (400/50) with avg relevance 0.780

=== Precision@K Evaluation ===
Question                                           P@3
What blood pressure threshold triggers medication? 1.00
Which first-line drug classes are recommended?    1.00
Average Precision@3: 1.000
```

## Troubleshooting

**ImportError for langchain?**
- Run: `pip install -r requirements.txt`

**Slow first run?**
- First run downloads embedding model (~100MB), then cached

**Out of memory?**
- Reduce `CHUNK_SIZE` in config.py

**No PDFs found?**
- Ensure .pdf files are in `data/` folder

## Next Steps

1. Run `python simple_demo.py` to see it work
2. Review `config.py` to understand tuning options
3. Add your PDFs to `data/` folder
4. Run `python main.py` with your data
5. Check Precision@K scores
6. Adjust config and re-run to improve
7. Move to Day 3 with proven retrieval quality

## Philosophy

**Measurement-driven, not guess-driven:**
- Every decision backed by Precision@K metrics
- Reproducible results
- Defensible for clinical applications
- Scalable to production

---

Ready? Run: `python simple_demo.py`
