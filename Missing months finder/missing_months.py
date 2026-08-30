import os
import re
from datetime import datetime

folder = r"D:\My Progress\Rainfall Pattern Analysis\1 jan 2020 - 31 dec 2024"

files = [f for f in os.listdir(folder) if f.endswith(".nc4")]

months = sorted(set(re.findall(r'(\d{6})', " ".join(files))))

print("✅ Files found:", len(files))
print("🗓️  Unique months found:", len(months)-2)
print("📅  Months (YYYYMM):", months)

expected = [datetime(y, m, 1).strftime("%Y%m") for y in range(2020, 2025) for m in range(1, 13)]

missing = sorted(set(expected) - set(months))

print("\n🚫 Missing months:", missing)
print(f"\n📊 Summary: You have {len(months)-2} months, missing {len(missing)} months.")
