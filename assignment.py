from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pulp


DATA_FILE = Path("Dataset_Anonymized_Invigilator_Assignment_Problem.csv")
OUTPUT_FILE = Path("Optimized_Invigilator_Assignments.csv")
SUMMARY_FILE = Path("Assignment_Solver_Summary.csv")

DEFAULT_DAILY_LIMIT = 3
RELAXATION_ATTEMPTS = (
    (3, 0.35),
    (3, 0.15),
    (4, 0.10),
)


def normalize_campus(raw_value: object) -> str:
    text = str(raw_value).strip()
    if not text or text.lower() == "nan":
        return "Unknown"
    if "1" in text:
        return "Cơ sở 1"
    if "2" in text:
        return "Cơ sở 2"
    return text


def parse_inputs(file_path: Path):
    
    df = pd.read_csv(file_path)
    required_columns = ["MS Ca thi", "MS của CÁN BỘ COI THI", "Ngày", "GIỜ", "Thời gian", "Cơ sở"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    shift_requirements = df.groupby("MS Ca thi").size().to_dict()
    shifts = list(shift_requirements.keys())
    staff = sorted(df["MS của CÁN BỘ COI THI"].dropna().astype(str).unique().tolist())

    shift_meta = {}
    for shift_id in shifts:
        shift_data = df[df["MS Ca thi"] == shift_id].iloc[0]
        date_str = str(shift_data["Ngày"]).split(" ")[0]
        time_str = str(shift_data["GIỜ"]).replace("g", ":")
        start_dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
        end_dt = start_dt + timedelta(minutes=int(shift_data["Thời gian"]))
        shift_meta[shift_id] = {
            "date": date_str,
            "start": start_dt,
            "end": end_dt,
            "campus": normalize_campus(shift_data["Cơ sở"]),
        }

    overlapping_pairs = []
    for i in range(len(shifts)):
        for j in range(i + 1, len(shifts)):
            first_shift, second_shift = shifts[i], shifts[j]
            if shift_meta[first_shift]["date"] != shift_meta[second_shift]["date"]:
                continue
            latest_start = max(shift_meta[first_shift]["start"], shift_meta[second_shift]["start"])
            earliest_end = min(shift_meta[first_shift]["end"], shift_meta[second_shift]["end"])
            if latest_start < earliest_end:
                overlapping_pairs.append((first_shift, second_shift))

    return df, shift_requirements, shifts, staff, shift_meta, overlapping_pairs


def build_synthetic_preferences(staff: list[str]) -> dict[str, str]:
    groups = ["Cơ sở 1", "Cơ sở 2", "Balanced"]
    return {staff_id: groups[index % len(groups)] for index, staff_id in enumerate(staff)}


def location_penalty(preference: str, campus: str) -> float:
    if preference == "Balanced" or campus == "Unknown":
        return 0.0
    return 0.0 if preference == campus else 1.0


def summarize_schedule(schedule_df: pd.DataFrame, staff: list[str], target_workload: float, staff_preferences: dict[str, str]) -> dict[str, float]:
    if schedule_df.empty:
        return {
            "total_assignments": 0.0,
            "min_workload": 0.0,
            "max_workload": 0.0,
            "workload_gap": 0.0,
            "location_penalty": 0.0,
            "workload_std": 0.0,
        }

    workload_counts = schedule_df.groupby("MS của CÁN BỘ COI THI").size().reindex(staff, fill_value=0)
    workload_gap = float(sum(abs(count - target_workload) for count in workload_counts))

    location_penalty_total = 0.0
    for _, row in schedule_df.iterrows():
        staff_id = str(row["MS của CÁN BỘ COI THI"])
        campus = normalize_campus(row["Cơ sở"])
        location_penalty_total += location_penalty(staff_preferences.get(staff_id, "Balanced"), campus)

    return {
        "total_assignments": float(len(schedule_df)),
        "min_workload": float(workload_counts.min()),
        "max_workload": float(workload_counts.max()),
        "workload_gap": workload_gap,
        "location_penalty": float(location_penalty_total),
        "workload_std": float(workload_counts.std(ddof=0)),
    }


def build_and_solve_model(
    shifts: list,
    staff: list[str],
    shift_requirements: dict,
    shift_meta: dict,
    overlapping_pairs: list[tuple],
    staff_preferences: dict[str, str],
    daily_limit: int,
    location_weight: float,
):
    total_assignments_needed = sum(shift_requirements.values())
    target_workload = total_assignments_needed / len(staff)

    prob = pulp.LpProblem("Invigilator_Workload_Optimization", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", ((shift_id, staff_id) for shift_id in shifts for staff_id in staff), cat="Binary")
    alpha_minus = pulp.LpVariable.dicts("alpha_minus", staff, lowBound=0)
    alpha_plus = pulp.LpVariable.dicts("alpha_plus", staff, lowBound=0)

    for shift_id in shifts:
        prob += pulp.lpSum(x[shift_id, staff_id] for staff_id in staff) == shift_requirements[shift_id], f"Fulfill_Shift_{shift_id}"

    for first_shift, second_shift in overlapping_pairs:
        for staff_id in staff:
            prob += x[first_shift, staff_id] + x[second_shift, staff_id] <= 1, f"No_Overlap_{first_shift}_{second_shift}_{staff_id}"

    days = sorted({meta["date"] for meta in shift_meta.values()})
    for day in days:
        shifts_on_day = [shift_id for shift_id in shifts if shift_meta[shift_id]["date"] == day]
        for staff_id in staff:
            prob += pulp.lpSum(x[shift_id, staff_id] for shift_id in shifts_on_day) <= daily_limit, f"Max_Day_Load_{day}_{staff_id}"

    for staff_id in staff:
        prob += (
            pulp.lpSum(x[shift_id, staff_id] for shift_id in shifts)
            + alpha_minus[staff_id]
            - alpha_plus[staff_id]
            == target_workload
        ), f"Goal_Equity_{staff_id}"

    objective_terms = [alpha_minus[staff_id] + alpha_plus[staff_id] for staff_id in staff]
    for shift_id in shifts:
        campus = shift_meta[shift_id]["campus"]
        for staff_id in staff:
            penalty = location_penalty(staff_preferences.get(staff_id, "Balanced"), campus)
            if penalty:
                objective_terms.append(location_weight * penalty * x[shift_id, staff_id])

    prob += pulp.lpSum(objective_terms), "Minimize_Inequity_And_Travel"

    solver = pulp.PULP_CBC_CMD(msg=False)
    start_time = time.perf_counter()
    prob.solve(solver)
    elapsed_seconds = time.perf_counter() - start_time

    schedule_rows = []
    num_variables = len(prob.variables())
    num_constraints = len(prob.constraints)

    if prob.status == pulp.LpStatusOptimal:
        for shift_id in shifts:
            for staff_id in staff:
                if x[shift_id, staff_id].varValue is not None and x[shift_id, staff_id].varValue > 0.5:
                    schedule_rows.append(
                        {
                            "MS Ca thi": shift_id,
                            "Ngày": shift_meta[shift_id]["date"],
                            "GIỜ": shift_meta[shift_id]["start"].strftime("%H:%M"),
                            "Cơ sở": shift_meta[shift_id]["campus"],
                            "MS của CÁN BỘ COI THI": staff_id,
                        }
                    )

    return prob.status, elapsed_seconds, pd.DataFrame(schedule_rows), target_workload, num_variables, num_constraints


def build_baseline_summary(df: pd.DataFrame, staff: list[str], staff_preferences: dict[str, str], target_workload: float) -> dict[str, float]:
    baseline_df = df.copy()
    baseline_df["MS của CÁN BỘ COI THI"] = baseline_df["MS của CÁN BỘ COI THI"].astype(str)
    return summarize_schedule(baseline_df, staff, target_workload, staff_preferences)


def main() -> None:
    df, shift_requirements, shifts, staff, shift_meta, overlapping_pairs = parse_inputs(DATA_FILE)
    staff_preferences = build_synthetic_preferences(staff)
    target_workload = sum(shift_requirements.values()) / len(staff)

    baseline_summary = build_baseline_summary(df, staff, staff_preferences, target_workload)

    best_result = None
    best_status = None
    best_elapsed = 0.0
    best_config = None

    best_num_vars = 0
    best_num_cons = 0

    for attempt_idx, (daily_limit, location_weight) in enumerate(RELAXATION_ATTEMPTS, 1):
        print(f"Attempt {attempt_idx}: daily_limit={daily_limit}, location_weight={location_weight} ... ", end="")
        status, elapsed_seconds, result_df, model_target, num_vars, num_cons = build_and_solve_model(
            shifts=shifts,
            staff=staff,
            shift_requirements=shift_requirements,
            shift_meta=shift_meta,
            overlapping_pairs=overlapping_pairs,
            staff_preferences=staff_preferences,
            daily_limit=daily_limit,
            location_weight=location_weight,
        )
        print(f"{pulp.LpStatus[status]} ({elapsed_seconds:.2f}s)")

        if status == pulp.LpStatusOptimal:
            best_result = result_df
            best_status = status
            best_elapsed = elapsed_seconds
            best_num_vars = num_vars
            best_num_cons = num_cons
            best_config = {
                "daily_limit": daily_limit,
                "location_weight": location_weight,
                "target_workload": model_target,
            }
            break

    summary_rows = [
        {
            "solution": "baseline",
            **baseline_summary,
            "solve_seconds": 0.0,
            "daily_limit": DEFAULT_DAILY_LIMIT,
            "location_weight": 0.0,
        }
    ]

    if best_result is not None and best_config is not None:
        best_result.to_csv(OUTPUT_FILE, index=False)
        optimized_summary = summarize_schedule(best_result, staff, best_config["target_workload"], staff_preferences)
        summary_rows.append(
            {
                "solution": "optimized",
                **optimized_summary,
                "solve_seconds": best_elapsed,
                "daily_limit": best_config["daily_limit"],
                "location_weight": best_config["location_weight"],
            }
        )

        pd.DataFrame(summary_rows).to_csv(SUMMARY_FILE, index=False)

        print("\n" + "=" * 60)
        print("         INVIGILATOR ASSIGNMENT PROBLEM - RESULTS")
        print("=" * 60)

        print(f"\n--- Model Complexity ---")
        print(f"  Shifts (|J|):              {len(shifts)}")
        print(f"  Staff  (|I|):              {len(staff)}")
        print(f"  Binary variables (x_ij):   {len(shifts) * len(staff)}")
        print(f"  Deviation variables (a+/a-): {2 * len(staff)}")
        print(f"  Total variables:           {best_num_vars}")
        print(f"  Total constraints:         {best_num_cons}")
        print(f"  Overlapping shift pairs:   {len(overlapping_pairs)}")
        print(f"  Theoretical complexity:    NP-Hard (ILP)")

        print(f"\n--- Solver Info ---")
        print(f"  Solver:           PuLP CBC (Branch & Cut)")
        print(f"  Status:           {pulp.LpStatus[best_status]}")
        print(f"  Solve time:       {best_elapsed:.2f} seconds")
        print(f"  Daily limit:      {best_config['daily_limit']}")
        print(f"  Location weight:  {best_config['location_weight']}")

        print(f"\n--- Performance Comparison: Baseline vs Optimized ---")
        print(f"  {'Metric':<25} {'Baseline':>12} {'Optimized':>12} {'Change':>12}")
        print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*12}")
        for metric in ["total_assignments", "min_workload", "max_workload", "workload_gap", "workload_std", "location_penalty"]:
            b = baseline_summary[metric]
            o = optimized_summary[metric]
            delta = o - b
            sign = "+" if delta > 0 else ""
            print(f"  {metric:<25} {b:>12.2f} {o:>12.2f} {sign}{delta:>11.2f}")
        print(f"  {'target_workload':<25} {best_config['target_workload']:>12.2f}")

        print(f"\n--- Synthetic Location Preferences ---")
        pref_counts = {}
        for pref in staff_preferences.values():
            pref_counts[pref] = pref_counts.get(pref, 0) + 1
        ascii_map = {"Cơ sở 1": "Campus 1", "Cơ sở 2": "Campus 2", "Balanced": "Balanced"}
        for group, count in sorted(pref_counts.items()):
            display_name = ascii_map.get(group, group)
            print(f"  {display_name}: {count} staff")

        print(f"\nResults exported to '{OUTPUT_FILE.name}' and '{SUMMARY_FILE.name}'")
        print("=" * 60)
    else:
        pd.DataFrame(summary_rows).to_csv(SUMMARY_FILE, index=False)
        print("Could not find an optimal solution after relaxation attempts.")
        print(f"Baseline summary exported to '{SUMMARY_FILE.name}'")


if __name__ == "__main__":
    main()