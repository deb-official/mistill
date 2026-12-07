"""Check preprocessing damage relevant to the reasoning-prompt design:
1. do digits/numbers survive (EF 35%, creatinine values)?
2. is there a 'discharge diagnosis' section that leaks the labels?
3. what does a full note look like, section-wise?
"""
import sys, re
import pandas as pd

df = pd.read_csv(sys.argv[1])

# 1. digits
has_digit = df.text.str.contains(r"\d", regex=True)
print(f"notes containing any digit: {has_digit.mean()*100:.1f}%")
sample = df.text.iloc[3]
nums = re.findall(r"[a-z]+ \d+(?: \d+)?", sample)[:12]
print("sample numeric contexts:", nums)

# 2. discharge diagnosis section
has_dd = df.text.str.contains("discharge diagnosis")
print(f"\nnotes containing 'discharge diagnosis': {has_dd.mean()*100:.1f}%")
i = df.index[has_dd][0]
t = df.text.iloc[i]
pos = t.find("discharge diagnosis")
print(f"--- text around 'discharge diagnosis' (note {df.note_id.iloc[i]}) ---")
print(t[pos:pos+400])
print(f"--- gold labels for that note ---")
print(df.labels.iloc[i])

# 3. common section headers (rough scan on 200 notes)
sec_names = ["chief complaint","history of present illness","past medical history",
             "brief hospital course","physical exam","pertinent results",
             "medications on admission","discharge medications","discharge disposition",
             "discharge diagnosis","discharge condition","discharge instructions"]
sub = df.text.head(200)
print("\nsection-header coverage in first 200 notes:")
for s_ in sec_names:
    print(f"  {s_:35s} {sub.str.contains(s_).mean()*100:5.1f}%")

# 4. ef mention check (cardiac example from the paper figure)
ef = df.text.str.contains(r"ef \d+|ejection fraction", regex=True)
print(f"\nnotes mentioning EF/ejection fraction: {ef.mean()*100:.1f}%")
j = df.index[ef][0]
t2 = df.text.iloc[j]
m = re.search(r".{120}(ef \d+|ejection fraction).{120}", t2)
print("EF context:", m.group(0) if m else "(pattern spans differently)")
