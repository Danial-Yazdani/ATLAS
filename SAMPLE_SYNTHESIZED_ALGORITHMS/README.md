# Best Discovered Algorithms Reported in the Paper

This folder contains the repository records for the four best discovered
algorithms reported in the paper under the default **ATLAS** settings.

For each benchmark problem, the folder provides the LLM-generated algorithm name, natural-language
description, and source code as both a JSON record and a standalone Python file.

These files are the repository counterpart to the paper appendix subsection
"Best Algorithms Found by ATLAS Under the Default Settings." 

The runs used the following settings:

- **LLM used**: GPT-5-mini with low reasoning effort
- **Termination**: 500 synthesized algorithm evaluations per run
- **Number of Runs**: 5 independent runs per problem

---

## Algorithms

### Flow Shop Scheduling (FSS)
**File**: `FSS/Priority-Seeded_Prefix-Guided_Large_Neighborhood_Search_with_Lightweight_Anneal`

---

### Capacitated Vehicle Routing (CVRP)
**File**: `CVRP/Hybrid_Multi-Start_Clustered-Repair_Large_Neighborhood_Search_for_CVRP`

---

### Capacitated Vehicle Routing with Time Windows (CVRPTW)
**File**: `CVRPTW/Large-Neighborhood_Search_with_Time-Aware_Regret_Repair_for_CVRPTW`

---

### Quadratic Assignment Problem (QAP)
**File**: `QAP/Hierarchical_Spectral-Memetic_Solver_with_Block_Neighborhoods_and_Cycle_Diversification`

---

## Notes

- All algorithms are deterministic given a fixed random seed (`seed=42`).
- These algorithms were generated with no human intervention — names, descriptions, and code are entirely LLM-authored.
- The algorithms are published as-is from ATLAS runs and may contain minor LLM artefacts (e.g., unused helper functions left over from intermediate synthesis and refinement steps).
- The contents should not be interpreted as a permanent or exhaustive set of best algorithms.
