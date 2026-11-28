import subprocess
import sys
import os
import glob
import time
import pandas as pd


def run_all_pipelines(source_dir="."):
    # Εντοπισμός όλων των scripts εκτός από τα βοηθητικά εργαλεία
    ignore_files = {"run_all_experiments.py", "export_code_appendix_pdf.py"}
    py_files = sorted([
        f for f in glob.glob(os.path.join(source_dir, "*.py"))
        if os.path.basename(f) not in ignore_files
    ])

    if not py_files:
        print("Δεν βρέθηκαν scripts προς εκτέλεση.")
        return

    summary_records = []
    log_filename = "../Project 2/all_results_log.txt"

    print(f"Εντοπίστηκαν {len(py_files)} pipelines προς εκτέλεση...\n")

    with open(log_filename, "w", encoding="utf-8") as log_file:
        for idx, script_path in enumerate(py_files, 1):
            script_name = os.path.basename(script_path)
            print(f"[{idx}/{len(py_files)}] Εκτέλεση: {script_name}...")

            start_time = time.time()

            # Εκτέλεση του κάθε script με το ίδιο python interpreter
            process = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace"
            )

            elapsed = round(time.time() - start_time, 2)
            success = (process.returncode == 0)

            # Καταγραφή σύνοψης
            status_str = "SUCCESS" if success else "FAILED"
            summary_records.append({
                "Script": script_name,
                "Status": status_str,
                "Runtime_Seconds": elapsed,
                "Error_Message": process.stderr.strip() if not success else ""
            })

            # Εγγραφή αναλυτικού log
            header_banner = f"\n{'=' * 25} [{script_name}] - {status_str} ({elapsed}s) {'=' * 25}\n"
            log_file.write(header_banner)
            if success:
                log_file.write(process.stdout)
            else:
                log_file.write("--- STDOUT ---\n" + process.stdout + "\n")
                log_file.write("--- STDERR (ERROR) ---\n" + process.stderr + "\n")
            log_file.flush()

            print(f"    -> Κατάσταση: {status_str} σε {elapsed}s")

    # Εξαγωγή πίνακα εκτέλεσης σε CSV
    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv("execution_summary.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 50)
    print("Η εκτέλεση ολοκληρώθηκε!")
    print(f"1. Αναλυτικά αποτελέσματα & prints: '{log_filename}'")
    print("2. Σύνοψη εκτέλεσης (χρόνοι/σφάλματα): 'execution_summary.csv'")
    print("=" * 50)


if __name__ == "__main__":
    run_all_pipelines()