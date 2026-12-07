"""Rebuild the PaySim dataset: python join_dataset.py  -> paysim_dataset.zip (unzip it to get the CSV)."""
import glob, os
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "paysim_dataset.zip"), "wb") as out:
    for p in sorted(glob.glob(os.path.join(d, "paysim_dataset.zip.part*"))):
        out.write(open(p, "rb").read())
print("Created paysim_dataset.zip - unzip it to get PS_20174392719_1491204439457_log.csv")
