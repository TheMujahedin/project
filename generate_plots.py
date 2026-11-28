import os
import glob
import re
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "exp_results"

def parse_result_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    summary = {"file": os.path.basename(filepath)}
    queries = []
    cur_q = None

    for line in lines:
        if line.startswith("Query:"):
            if cur_q:
                queries.append(cur_q)
            seq_id = line.split(":", 1)[1].strip()
            cur_q = {
                "seq_id": seq_id,
                "type": "illumination" if seq_id.startswith("i_") else "viewpoint",
                "candidates": 0,
                "before_r5": 0.0, "before_r10": 0.0, "before_ap10": 0.0,
                "after_r5": 0.0,  "after_r10": 0.0,  "after_ap10": 0.0,
            }
        elif cur_q is not None and ":" in line:
            k, v = [x.strip() for x in line.split(":", 1)]
            if k == "Candidates":
                cur_q["candidates"] = int(v)
            elif k == "Before-Recall@5":
                cur_q["before_r5"] = float(v)
            elif k == "Before-Recall@10":
                cur_q["before_r10"] = float(v)
            elif k == "Before-AP@10":
                cur_q["before_ap10"] = float(v)
            elif k == "After-Recall@5":
                cur_q["after_r5"] = float(v)
            elif k == "After-Recall@10":
                cur_q["after_r10"] = float(v)
            elif k == "After-AP@10":
                cur_q["after_ap10"] = float(v)
            elif k.startswith("Mean") or k.startswith("Average") or k.startswith("Valid") or k.startswith("Accurate"):
                if cur_q:
                    queries.append(cur_q)
                    cur_q = None
                summary[k] = None if v == "NA" else float(v)
        elif ":" in line:
            k, v = [x.strip() for x in line.split(":", 1)]
            summary[k] = None if v == "NA" else float(v)

    if cur_q:
        queries.append(cur_q)

    return summary, pd.DataFrame(queries)

def main():
    files = sorted(glob.glob(os.path.join(OUT_DIR, "*.txt")))
    if not files:
        print("Δεν βρέθηκαν αρχεία αποτελεσμάτων στο exp_results/!")
        return

    all_summaries = []
    iv_records = []

    for fp in files:
        fname = os.path.basename(fp)
        summary, df_q = parse_result_file(fp)

        m_test = re.match(r"test_([a-z]+)_D(\d+)\.txt", fname)
        if m_test:
            summary["split"] = "test"
            summary["method"] = m_test.group(1).upper()
            summary["D"] = int(m_test.group(2))
            summary["C"] = 50
        else:
            summary["split"] = "validation"
            summary["method"] = "EXACT"
            summary["D"] = 5000
            m_c = re.search(r"_C(\d+)", fname)
            summary["C"] = int(m_c.group(1)) if m_c else 50

        if not df_q.empty:
            summary["queries_lt_C"] = int((df_q["candidates"] < summary["C"]).sum())
            for seq_type in ["illumination", "viewpoint"]:
                sub = df_q[df_q["type"] == seq_type]
                if not sub.empty:
                    iv_records.append({
                        "file": fname,
                        "split": summary["split"],
                        "method": summary["method"],
                        "D": summary["D"],
                        "seq_type": seq_type,
                        "Before_R5": sub["before_r5"].mean(),
                        "After_R5": sub["after_r5"].mean(),
                        "Before_R10": sub["before_r10"].mean(),
                        "After_R10": sub["after_r10"].mean(),
                        "Before_MAP10": sub["before_ap10"].mean(),
                        "After_MAP10": sub["after_ap10"].mean(),
                    })

        all_summaries.append(summary)

    df_sum = pd.DataFrame(all_summaries)
    df_sum.to_csv("summary_results.csv", index=False)

    df_iv = pd.DataFrame(iv_records)
    df_iv.to_csv("illum_vs_viewpoint.csv", index=False)
    print("Αποθηκεύτηκαν τα summary_results.csv και illum_vs_viewpoint.csv!")

    df_test = df_sum[df_sum["split"] == "test"].sort_values(["method", "D"])
    if df_test.empty:
        return

    methods = ["EXACT", "LSH", "HYPERCUBE", "IVFFLAT", "IVFPQ"]

    # 1. mAP@10 Before vs After vs D
    plt.figure(figsize=(9, 5.5))
    for m in methods:
        sub = df_test[df_test["method"] == m]
        if sub.empty:
            continue
        plt.plot(sub["D"], sub["MeanAfterMAP@10"], marker="o", linewidth=2, label=f"{m} (After RANSAC)")
        plt.plot(sub["D"], sub["MeanBeforeMAP@10"], marker="x", linestyle="--", alpha=0.6, label=f"{m} (Before)")
    plt.xscale("log")
    plt.xticks([1000, 5000, 10000, 25000], ["1000", "5000", "10000", "25000"])
    plt.xlabel("Πλήθος Distractors D (MIRFlickr)")
    plt.ylabel("mAP@10")
    plt.title("Σύγκριση mAP@10 Πριν και Μετά τη Γεωμετρική Επαλήθευση (Test Set)")
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig("plot_map10_before_after.png", dpi=200)
    plt.close()

    # 2. Illumination vs Viewpoint (Exact Search)
    df_iv_exact = df_iv[(df_iv["split"] == "test") & (df_iv["method"] == "EXACT")].sort_values("D")
    if not df_iv_exact.empty:
        plt.figure(figsize=(8, 5))
        for st, col in [("illumination", "tab:orange"), ("viewpoint", "tab:blue")]:
            sub = df_iv_exact[df_iv_exact["seq_type"] == st]
            plt.plot(sub["D"], sub["After_MAP10"], marker="o", color=col, linewidth=2, label=f"{st.capitalize()} (After)")
            plt.plot(sub["D"], sub["Before_MAP10"], marker="s", color=col, linestyle="--", alpha=0.6, label=f"{st.capitalize()} (Before)")
        plt.xscale("log")
        plt.xticks([1000, 5000, 10000, 25000], ["1000", "5000", "10000", "25000"])
        plt.xlabel("Πλήθος Distractors D")
        plt.ylabel("mAP@10")
        plt.title("Illumination vs Viewpoint: Επίδραση Γεωμετρικής Επανακατάταξης (Exact)")
        plt.grid(True, linestyle=":", alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.savefig("plot_illum_vs_viewpoint.png", dpi=200)
        plt.close()

    # 3. Accurate Homography Rate (< 5px) vs D
    plt.figure(figsize=(8, 5))
    for m in methods:
        sub = df_test[df_test["method"] == m]
        if sub.empty:
            continue
        plt.plot(sub["D"], sub["AccurateHomographyRate5px"] * 100.0, marker="^", linewidth=2, label=m)
    plt.xscale("log")
    plt.xticks([1000, 5000, 10000, 25000], ["1000", "5000", "10000", "25000"])
    plt.xlabel("Πλήθος Distractors D")
    plt.ylabel("Accurate Homography Rate (< 5px) [%]")
    plt.title("Ποσοστό Επιτυχών Ομογραφιών (< 5px Corner Error) επί των 115 ζευγών")
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot_homography_accuracy.png", dpi=200)
    plt.close()

    # 4. Χρόνοι Εκτέλεσης (Candidate Retrieval vs RANSAC) για D=25000
    df_d25 = df_test[df_test["D"] == 25000]
    if not df_d25.empty:
        plt.figure(figsize=(8, 5))
        x = range(len(df_d25))
        plt.bar(x, df_d25["AverageCandidateTimeMs"], label="Ανάκτηση Υποψηφίων (ms)")
        plt.bar(x, df_d25["AverageVerificationTimeMs"], bottom=df_d25["AverageCandidateTimeMs"], label="SIFT Matching + RANSAC (ms)")
        plt.xticks(x, df_d25["method"])
        plt.ylabel("Μέσος Χρόνος ανά Query (ms)")
        plt.title("Ανάλυση Χρόνου Εκτέλεσης ανά Στάδιο (Test Set, D = 25000)")
        plt.grid(True, axis="y", linestyle=":", alpha=0.7)
        plt.legend()
        plt.tight_layout()
        plt.savefig("plot_times_breakdown.png", dpi=200)
        plt.close()

    print("Δημιουργήθηκαν επιτυχώς τα 4 PNG διαγράμματα!")

if __name__ == "__main__":
    main()