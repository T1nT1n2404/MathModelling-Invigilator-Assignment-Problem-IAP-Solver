# Invigilator Assignment Problem (IAP) Solver

This repository contains a Python-based optimization script used to automate and optimize the assignment of invigilators (staff) to examination shifts. It formulates the challenge as an **Integer Linear Programming (ILP)** problem and solves it using the `pulp` library.

The script respects various constraints such as absolute shift non-overlapping, maximum daily workload limits, and attempts to evenly balance the assignment load across all available staff while minimizing penalties for traveling across different campuses.

## Features

- **Pulp-based Optimization**: Implements an exact ILP methodology to find mathematically optimal assignments. 
- **Conflict Resolution**: Ensures that no staff member is scheduled for overlapping shifts on the same day.
- **Workload Balancing**: Automatically calibrates optimal limits and targets to balance total assignments seamlessly among all available personnel (`target_workload = total_requirements / total_staff`).
- **Location Consideration**: Minimizes transition penalties if a staff member has shifts at campuses different from their ideal preference or back-to-back shifts at different locations.
- **Auto-Relaxation**: Dynamically adjusts strict conditions (such as the upper boundary of daily assignments or location weighting) if a mathematically constrained problem fails to solve smoothly sequentially.

## Requirements

Ensure you have Python installed, alongside the requirements listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```
*(Main dependencies: `pandas` and `pulp`)*

## Input Dataset Format

The solver ingests assignment requirements from `Dataset_Anonymized_Invigilator_Assignment_Problem.xlsx - Sheet1.csv`.
The CSV file must contain the following required columns:
- `MS Ca thi`: Shift ID
- `MS của CÁN BỘ COI THI`: Invigilator ID
- `Ngày`: Date of the shift
- `GIỜ`: Start time of the shift (e.g., `07g00`)
- `Thời gian`: Duration in minutes
- `Cơ sở`: Campus Location (e.g., `Cơ sở 1`, `Cơ sở 2`)

## Usage

Run the optimization script from your terminal:

```bash
python assignment.py
```

## Outputs

Upon successful execution, the script automatically exports the following files:
1. **`Optimized_Invigilator_Assignments.csv`**: Contains the full schedule with the mapped optimal staff-to-shift assignments.
2. **`Assignment_Solver_Summary.csv`**: Provides performance metrics comparing the *baseline* dataset configuration to the *optimized* solution (detailing changes in max/min workloads, gaps, std deviation, total location penalties, and solver execution time).

### Command-Line Summary

The command line will also display a detailed diagnostic summary:
- Model Complexity (Variables, constraints)
- Solver Info (Status, solve time)
- Performance Comparison (Workload balance baseline vs. optimized)
- Synthetic Location Preferences (A summary of staff allocations)
