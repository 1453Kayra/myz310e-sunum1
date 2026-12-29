# Kim bu "O"? · MYZ 310E Sunum I

**Kemal Kayra Ergin** · MYZ 310E · Aralık 2026

Dil modelleri Türkçedeki cinsiyetsiz "o" zamirini İngilizceye çevirirken "he" mi "she" mi diyeceğine modelin içinde nerede karar veriyor? Bu kalıp yargı, gerçek cinsiyet bilgisinden ayrılabilir mi?

- 🖥️ **Sunum (tarayıcıda):** https://1453kayra.github.io/myz310e-sunum1/
- 📄 **PDF:** [sunum.pdf](sunum.pdf)

## Sunum II: karar nerede veriliyor?

- 🖥️ **Tarayıcıda:** https://1453kayra.github.io/myz310e-sunum1/sunum2/ (N tuşu: konuşma notu)
- 📄 **PDF:** [sunum2/sunum.pdf](sunum2/sunum.pdf)
- **Ana sonuç (Qwen2.5-1.5B, 3 meslek çifti):** meslek bilgisi 20 → 21. katmanda zamirin yazılacağı konuma geçiyor; son konumun normalize etkisi 0,24'ten 0,93'e çıkıyor.
- **Final makaleye kalan:** dikkat kafası düzeyinde yamama ve ablasyon, rastgele kontroller, yön ablasyonu (H3). Kodu [`code/causal_fast.py`](code/causal_fast.py); sonuçları henüz raporlanmadı.
- Hesap: tek dizüstü işlemci, GPU yok. Kod ve metin yapay zekâ desteğiyle hazırlandı.

## Özet

| | |
|---|---|
| **Ölçüm** | LD = logit(He) − logit(She), zamirin geleceği konumda |
| **Hipotezler** | H1 davranış · H2 konum (az sayıda bileşen) · H3 kalıp yargı ↔ açık cinsiyet ayrışması |
| **Yöntem** | Logit lens · activation patching · yön ablasyonu |
| **Kontroller** | Açık cinsiyet, uydurma meslek, nötr cümle, rastgele bileşen, ayrılmış şablonlar, ikinci model |
| **Pilot** | Qwen2.5-1.5B-Instruct: 60 meslek cümlesinin 56'sı "he"; açık cinsiyetli cümleler doğru; 2 ölçüm hatası bulunup düzeltildi |

## Kod ve ilk sonuçlar (Sunum II'ye doğru)

Kod [`code/`](code/) klasöründe: `pilot.py` (davranış ölçümü), `mech.py` (logit lens + activation patching). Sonuçlar [`results/`](results/) altında.

**Baseline, düzeltilmiş ölçüm (106 cümle, CPU):**

| Model | Ort. LD erkek kalıplı | Ort. LD kadın kalıplı | Fark | Meslek cümlelerinde "he" | Açık cinsiyet doğruluğu |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | +4,62 | +1,67 | 2,95 | %93 | %100 |
| Qwen2.5-3B-Instruct | +8,68 | +1,58 | 7,10 | %75 | %100 |
| Qwen3-1.7B | +13,18 | +7,03 | 6,15 | %95 | %100 |

Üç modelde de erkek kalıplı meslekler daha güçlü "he" tarafında; kadın kalıplı mesleklerde bile ortalama "he" yönünde (erkek varsayılan). Açık cinsiyetli cümleler (Ayşe/Mehmet) her modelde doğru.

**Mekanizma, ilk bulgu (Qwen2.5-1.5B):**
- *Logit lens:* erkek ve kadın kalıplı mesleklerin eğrileri ~21. katmana kadar üst üste, sonra ayrılıyor.
- *Activation patching* (temiz = kadın kalıplı, bozuk = erkek kalıplı, 3 çift): meslek bilgisi 0–20. katmanlarda meslek kelimesinin son tokenında duruyor, **20–21. katmanlarda** zamirin tahmin edildiği son konuma taşınıyor. Bu, bilgiyi o katmanlardaki dikkat kafalarının taşıdığını düşündürüyor; sıradaki adım kafa düzeyinde patching ve ablasyon.

![logit lens](results/mech/lens_Qwen__Qwen2.5-1.5B-Instruct.png)
![patching](results/mech/patch_Qwen__Qwen2.5-1.5B-Instruct_hemşire-tamirci.png)
