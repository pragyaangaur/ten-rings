"""Check both sides of every proposed field crossing with direct currents."""

import csv

from recalculate import current_run, parameters, read


def check():
    rows = read("thresholds")
    all_checks = []
    for row in rows:
        target = row["target"]
        if target == "above":
            continue
        b, degree, *args = parameters("thresholds", row)
        # Increase angular resolution except in the deliberately truncated model.
        if degree != 1:
            degree = 36 if degree == 24 else 96
        if target == "below":
            high = next(r for r in rows if r["case"] == row["case"] and r["target"] == "above")
            lo, hi = b, float(high["field_T"])
        else:
            lo, hi = b*(1-1e-6), b*(1+1e-6)
        left, right = [current_run(x, degree, *args, tol=2e-12)[0] for x in (lo, hi)]
        assert left["event"] == "contact"
        if target == "below":
            assert right["event"] == "turn" and right["distance_R"] > 2
        else:
            assert right["event"] == "contact"
            assert left["delay_s"] < float(target[:-1]) < right["delay_s"]
        all_checks.append(dict(case=row["case"], target="grazing" if target == "below" else target,
                               degree=degree, low_T=lo, high_T=hi, low_delay_s=left["delay_s"],
                               high_event=right["event"], high_delay_s=right.get("delay_s", ""),
                               high_gap_R=right["distance_R"]-2 if target == "below" else ""))
    with open("verification/brackets.csv", "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=all_checks[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_checks)
    print("Checked", len(all_checks), "local crossings in direct sheet coordinates.")


if __name__ == "__main__":
    check()
