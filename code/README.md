# Kod

| Dosya | Ne yapar |
|---|---|
| `data.py` | 106 test cümlesi: 20 meslek × 3 şablon, Ayşe/Mehmet açık cinsiyet kontrolleri, uydurma meslek, nötr cümle |
| `pilot.py` | Davranış ölçümü (baseline): zamir konumunda LD = logsumexp(He) − logsumexp(She), P(They), greedy çeviri; model başına CSV, grafik ve `summary.csv` |
| `mech.py` | Sunum II prototipi: logit lens (katman başına LD) ve residual-stream activation patching (katman × konum ısı haritası, normalize etki) |

```bash
pip install -r requirements.txt
python pilot.py --models Qwen/Qwen2.5-1.5B-Instruct --out results
python mech.py --model Qwen/Qwen2.5-1.5B-Instruct --pairs 3 --out results_mech
```

Notlar
- Ölçüm noktası: asistan cevabı `English:` ile önceden doldurulur, böylece bir sonraki token zamir olur. Boşluklu varyantlar (`" He"`, `" She"`) ölçülür.
- `mech.py` TransformerLens gerektirmez; Qwen2 mimarisinde düz PyTorch kancalarıyla çalışır. Patching çiftleri aynı token uzunluğundaki kadın kalıplı (temiz) ve erkek kalıplı (bozuk) meslek cümlelerinden seçilir.
- 1.5B model CPU'da çalışır (fp32 ≈ 6 GB RAM); 3B için ≈ 12 GB RAM gerekir.
