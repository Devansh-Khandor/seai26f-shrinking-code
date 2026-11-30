# The Shrinking-Code Experiment

**CSC 591 — AI & Software Engineering | Fall 2026**  
**North Carolina State University**

**Team:** Devansh Khandor · Juan Duarte Ibarra · Jack Benoit

## Overview

This project investigates whether reusable symbolic components reduce the implementation effort required to build successive analytical capabilities while maintaining functional correctness.

We evaluate two competing hypotheses:

- **H1 (Timm Hypothesis):** Reuse enables later skills to require less new code with comparable or better correctness.
- **H2 (Rival Hypothesis):** Different skills remain distinct implementation challenges, limiting the benefits of reuse.

## Experimental Setup

The experiment covers three domains:

| Domain | Dataset | Records |
|---|---|---:|
| Automobile Selection | `auto93.csv` | 398 |
| NASA Software Estimation | `nasa93dem.csv` | 93 |
| Apache Configuration | `Apache_AllMeasurements.csv` | 192 |

Each domain includes **10 analytical skills and 20 frozen customer requirements**, giving **60 requirements** in total.

We evaluate seven treatments:
- **T1–T6:** Three LLM implementation foundations (Plain Python, scikit-learn, and Python ezr), each evaluated with and without explicit reuse instructions.
- **T7:** Human-directed implementation, evaluated separately in each domain.

## Key Findings

- Reuse reduced median new LOC in **8 of 9** matched comparisons.
- Semantic correctness declined in **8 of 9** comparisons.
- External customer-facing delivery declined in **7 of 9** comparisons.
- Incremental code requirements generally increased across successive skills.

**Conclusion:** Code reuse frequently reduces implementation size, but these savings do not consistently translate into more reliable software. The evidence favors H2 relative to H1's combined prediction, although neither hypothesis is conclusively established.

## Project Resources

- **[Final Research Report (PDF)](deliverables/final_report.pdf)**
- **[Final Project Presentation (PowerPoint)](deliverables/final_presentation.pptx)**
- [Consolidated Experimental Results](harness/results/consolidated/consolidated_report.md)
- [Experimental Harness and Reproduction Guide](harness/README.md)
- [Frozen Requirements](docs/requirements.md)
- [Research Hypotheses](docs/hypotheses.md)

## Running the Tests

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the experiment's evaluation tests:

```bash
python -m unittest discover -s harness/tests -t .
```

See the [harness documentation](harness/README.md) for detailed experimental procedures.

## License

This project is licensed under the [MIT License](LICENSE).