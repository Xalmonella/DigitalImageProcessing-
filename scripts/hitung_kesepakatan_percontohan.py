import json

user_ratings = {
    'P01': 'A', 'P02': 'G', 'P03': 'A', 'P04': 'G',
    'P05': 'X', 'P06': 'X', 'P07': 'G', 'P08': 'A',
    'P09': 'G', 'P10': 'A', 'P11': 'X', 'P12': 'A',
    'P13': 'G', 'P14': 'A', 'P15': 'G', 'P16': 'X'
}

with open('dataset/label_sampel/catatan_sumber_dan_review.json') as f:
    ref = json.load(f)

ai_read = ref['exploratory_pilot_cirata_20260622']['first_visual_read_ai']

agreements = []
disagreements = []

print(f"{'ID':<5} | {'AI (Review 1)':<15} | {'User (Review 2)':<16} | {'Status':<12}")
print('-' * 55)

codes = ['A', 'G', 'X']
conf_mat = {c1: {c2: 0 for c2 in codes} for c1 in codes}

for pid, u_code in user_ratings.items():
    ai_item = ai_read[pid]
    a_code = ai_item['code']
    conf_mat[a_code][u_code] += 1
    
    if a_code == u_code:
        status = 'SEPAKAT'
        agreements.append(pid)
    else:
        status = 'BEDA'
        disagreements.append((pid, a_code, u_code, ai_item['reason']))
    print(f"{pid:<5} | {a_code:<15} | {u_code:<16} | {status:<12}")

total = len(user_ratings)
n_agree = len(agreements)
pct_agree = n_agree / total * 100

Po = n_agree / total
ai_counts = {c: sum(conf_mat[c][c2] for c2 in codes) for c in codes}
user_counts = {c: sum(conf_mat[c1][c] for c1 in codes) for c in codes}
Pe = sum((ai_counts[c] / total) * (user_counts[c] / total) for c in codes)
kappa = (Po - Pe) / (1 - Pe) if (1 - Pe) > 0 else 1.0

print('=' * 55)
print(f"Total Sampel: {total}")
print(f"Sepakat     : {n_agree} ({pct_agree:.1f}%)")
print(f"Berbeda     : {len(disagreements)} ({len(disagreements)/total*100:.1f}%)")
print(f"Cohen Kappa : {kappa:.3f}")
print('=' * 55)
print("Tabel Silang (Baris = AI, Kolom = User):")
print(f"{'':<6} | {'A':<6} | {'G':<6} | {'X':<6}")
for c1 in codes:
    print(f"{c1:<6} | {conf_mat[c1]['A']:<6} | {conf_mat[c1]['G']:<6} | {conf_mat[c1]['X']:<6}")

print("\nRincian Sampel Berbeda:")
for pid, a_c, u_c, reason in disagreements:
    print(f"- {pid}: AI = {a_c}, User = {u_c}")
    print(f"  Catatan AI sebelumnya: {reason}")

