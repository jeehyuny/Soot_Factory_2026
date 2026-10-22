import numpy as np

def save_cases_csv(path, cases):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label","composition","logM","CtoO","Teq"])
        for c in cases:
            w.writerow([c.label, c.comp, c.logM, c.cto, c.teq])

def delete_empty_fail_log(path):
    if path.exists():
        lines = path.read_text().splitlines()
        if len(lines) <= 1:
            path.unlink()
            return True
    return False