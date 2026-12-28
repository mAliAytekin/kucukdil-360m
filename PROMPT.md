# Projeyi sıfırdan kuran prompt

Aşağıdaki metin, boş bir klasörde çalışan bir kodlama ajanına (ör. Claude Code) verilmek üzere yazıldı. Ajan bu metinle deney defterini, yayın betiğini ve belgeleri yeniden üretir. Sayılar bu deneyin sonuçlarıdır. Ajan, kendi koşusunun bunlara yakın çıkıp çıkmadığını kontrol etmek için kullanır.

---

## Görev

Türkçe neredeyse hiç görmemiş küçük bir dil modeline, Türkçe için eğitilmiş bir modelin belirteçleyicisini (tokenizer) ve gömmelerini (embedding) aktaran kontrollü bir deney kur. Sonra aynı eğitim bütçesiyle olağan Türkçe ek eğitime göre fark olup olmadığını ölç.

**Araştırma sorusu.** Aynı hesaplama bütçesinde, belirteçleyicisi Türkçe bir sözlükle değiştirilen model, kendi belirteçleyicisiyle Türkçe eğitilen modelden daha iyi Türkçe öğrenir mi? Kazanç belirteçleyiciden mi, ödünç alınan gömmelerden mi gelir?

**Önceden belirlenen ana iddia.** Eşit hesapta D, B'den iyidir.

## Modeller ve veri

- **Alıcı model:** `HuggingFaceTB/SmolLM2-360M`. Sözlük boyutu 49.152; giriş ve çıkış gömmeleri bağlı (tied).
- **Verici model:** `BILGEM-AI/Bilge-embedding-1B`. Erişim için onay gerekiyor; lisansı `bilge-community-1.0`. Sözlüğü yaklaşık 144 bin parça.
  - Bu depodan yalnızca `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` ve `model.safetensors` indir.
  - Depodaki kodu asla çalıştırma: `trust_remote_code` kullanma, `modeling_*.py` dosyalarına dokunma.
- **Eğitim metni:**
  - Türkçe: `HuggingFaceFW/fineweb-2`, yapılandırma `tur_Latn`, akış (streaming) olarak okunur.
  - İngilizce tekrar: `HuggingFaceFW/fineweb-edu`, yapılandırma `sample-10BT`.
- **Test setleri:**
  - `BILGEM-AI/Hellaswag-TR`
  - `BILGEM-AI/ARC-Challenge-TR` (İngilizce asıl sorular aynı dosyada)
  - `BILGEM-AI/PIQA-TR` (validation; İngilizce asılları aynı dosyada)
  - `juletxara/turblimp`
  - `facebook/belebele` (`tur_Latn` ve `eng_Latn`)
- **Veri bölümü.** Sınav metinlerinin eğitimde geçmediğini koşu sırasında doğrula.

  | Kaynak | Belgeler | Kullanım |
  |---|---|---|
  | FineWeb-2 | 0–15.000 | Budama için parça sayımı |
  | FineWeb-2 | 15.000–16.000 | Türkçe BPB sınavı |
  | FineWeb-2 | 20.000'den sonrası | Eğitim |
  | FineWeb-Edu | 0–500 | İngilizce BPB sınavı |
  | FineWeb-Edu | 500–5.000 | Parça sayımı |
  | FineWeb-Edu | 5.000'den sonrası | İngilizce tekrar |

## Ortam

- Tek bir Jupyter defteri yaz. Defter Google Colab'da A100 80 GB ile yukarıdan aşağı çalışacak.
- Bütün dosyalar Google Drive'da `MyDrive/<proje-klasörü>` altına yazılır. Alt klasörler: `downloads/`, `data/`, `tokenizers/`, `models/`, `results/`.
- Colab dışında çalışırken proje klasörü `PROJE_KLASORU` ortam değişkeninden okunur.
- **Her adım kaldığı yerden devam etmeli:**
  - Biten indirme, eğitim ve ölçüm atlanır.
  - Eğitim her 20 dakikada kayıt noktası alır.
  - Ölçüm sonuçları her testten sonra diske yazılır.
- **Hugging Face girişi:** Token Colab Secrets'tan (`HF_TOKEN` ya da `HF`) okunur. Token asla ekrana basılmaz ve koda yazılmaz.
- **Defterin dili:** Açıklamalar ve değişken adları Türkçe. Açıklamalar sade olsun; okuyan makine öğrenmesi uzmanı değil. Her bölümün başında ne yapıldığını ve neden yapıldığını kısa maddelerle yaz.

## Deney kolları

| Kol | Başlangıç | Türkçe eğitim |
|---|---|---|
| A | SmolLM2 | Yok |
| B | SmolLM2, kendi sözlüğü | 500 MB Türkçe + %10 İngilizce tekrar |
| C | Sözlük değişmiş, gömmeler Bilge uzayından | Yok |
| D-eşit metin | C | B ile aynı 500 MB (daha az parça) |
| D-eşit hesap (ana kol) | C | B'nin gördüğü parça sayısı kadar; daha çok Türkçe metin |
| D-tekrar | C | Aynı 500 MB, B'nin parça sayısına ulaşana kadar tekrar tekrar |
| D-rastgele | Yeni parçaların gömmeleri rastgele | Eşit hesap |
| D-FOCUS | Benzerlik fastText uzayında | Eşit hesap |

- B, D-eşit metin ve D-eşit hesap üçer tohumla (0, 1, 2) koşulur. Tohum yalnızca eğitim dilimlerinin okunma sırasını değiştirir.
- Kontrol kolları tek tohumla koşulur.
- Ek bir başlatma: FVT. Yeni parçayı eski sözlükle böl, parçaların gömmelerinin ortalamasını al. Yalnızca eğitimsiz C olarak ölçülür.

## 1. Sözlüğü 49.152 parçaya budama

1. Bilge'nin `tokenizer.json` dosyasında gizli bir kesme (truncation) ayarı var: metinleri 2048 parçada kesiyor. Saymadan önce kesmeyi ve dolguyu (padding) kapat.
2. Bilge belirteçleyicisiyle Türkçe belge 0–15.000 ve İngilizce belge 500–5.000'i parçala, her parçanın kullanım sıklığını say.
3. Önce tek baytlık 256 temel parçayı ve özel işaretleri tut.
4. Sonra en sık parçadan başlayarak ekle. Bir parçayı eklerken, onu oluşturan birleştirme (merge) zincirindeki bütün ataları da ekle. 49.152'ye ulaşınca dur.
5. Parçaların eski sırasını koruyarak yeniden numaralandır. Özel işaretler eski numaralarını korumalı: bos=0, eos=1.
6. Birleştirme listesinde yalnızca iki yanı ve sonucu tutulan birleştirmeleri bırak.
7. **Kontroller:**
   - Sözlük tam 49.152 parça.
   - Özel işaretlerin numaraları değişmemiş.
   - Sınav metinleri parçalanıp geri birleştirildiğinde birebir aynı çıkıyor.
8. `id_map.json` dosyasını kaydet: budanmış numara → Bilge numarası.
9. **Karşılaştırma tablosu:** Türkçe belge 15.000–20.000 ve İngilizce sınav metinlerinde kelime başına parça sayısı. Beklenen değerler:

   | Belirteçleyici | Türkçe | İngilizce |
   |---|---|---|
   | SmolLM2 | 3,80 | 1,37 |
   | Bilge (tam) | 1,53 | 1,29 |
   | Bilge (budanmış) | 1,64 | 1,46 |

## 2. Gömme başlatma (C kolları)

SmolLM2'nin transformer gövdesine dokunma; yalnızca gömme tablosunu yeni sözlüğe göre yeniden kur.

- **Ortak parçalar** (yaklaşık 15.400): Aynı yazılışa sahip parçanın SmolLM2 gömmesini aynen kopyala.
- **Özel işaretler:** bos, eos ve pad için SmolLM2'nin `<|endoftext|>` gömmesini kopyala; diğerlerine bütün gömmelerin ortalamasını koy.
- **Yeni parçalar** (yaklaşık 33.500), Bilge yöntemi:
  1. Bilge'nin giriş gömmelerini al, budanmış sözlüğe göre sırala.
  2. Ortalamayı çıkar ve her satırı birim uzunluğa getir.
  3. Her yeni parça için ortak parçalar arasından kosinüs benzerliği en yüksek 50 komşuyu bul.
  4. Benzerliklere softmax yerine sparsemax uygula; zayıf komşular tam 0 ağırlık alır.
  5. Komşuların SmolLM2 gömmelerinin bu ağırlıklarla ortalamasını al.
- **FOCUS:** Bilge yönteminin aynısı; tek fark benzerlik uzayı. Budanmış sözlükle parçalanmış 500 MB eğitim metni üzerinde fastText skipgram eğit (300 boyut, 3 tur, minCount 1) ve benzerliği bu uzayda ölç.
- **Rastgele:** Yeni parçalara rastgele vektör ver. Her boyut, SmolLM2 gömmelerinin ortalaması ve standart sapmasıyla normal dağılımdan çekilir (tohum 0).
- **FVT:** Yeni parçayı SmolLM2 belirteçleyicisiyle böl ve parçaların gömmelerinin ortalamasını al. 21 tek baytlık parça SmolLM2'de yok; boş ortalama NaN üretir ve modeli bozar. Bu durumda genel ortalamayı kullan.
- **Ayarlar:** Model ayarlarında ve üretim ayarlarında bos, eos ve pad numaralarını yeni belirteçleyiciye göre güncelle.
- **Kontrol:** Bütün değerler sonlu olmalı (NaN ya da sonsuz yok). Kısa bir metin üretim testi yap; model yalnızca özel işaret değil, gerçek metin üretmeli.

## 3. Eğitim

- **Veri akışı:**
  - Türkçe belgeleri sırayla oku. Okunan İngilizce bayt miktarını Türkçenin %10'unda tutacak şekilde araya İngilizce belge serpiştir.
  - B ve D aynı belgeleri aynı sırayla görür.
  - Her belgeyi özel işaret eklemeden parçala ve sonuna yalnızca eos koy. bos eğitimde hiç kullanılmaz.
  - Bütün belgeleri uç uca ekle ve 16 bitlik dizi olarak Drive'a önbellekle. Önbellek adı belirteçleyicinin özetini ve bütçeyi içersin.
- **Bütçe** iki biçimde verilebilir:
  - Türkçe metin miktarı (MB).
  - Toplam parça sayısı. Eşit hesap kolu B'nin parça sayısını hedefler. Gereken metin miktarını D-eşit metin kolunun MB başına parça oranından hesapla ve eksik metni indir.
- **Dizi ve batch:**
  - Diziyi 1024 parçalık dilimlere kes; dilimlerin sırasını tohuma göre karıştır.
  - Her adım 32 dilim işler (32.768 parça).
  - Mikro batch boyunu GPU belleğine göre otomatik seç (16, 8 ya da 4) ve gradyan biriktir.
- **Optimizasyon:**
  - AdamW, betas (0,9; 0,95).
  - Gömmeler: öğrenme hızı 1e-3, ağırlık azaltma 0.
  - Gövde matrisleri: öğrenme hızı 2e-4, ağırlık azaltma 0,1.
  - Gövdenin tek boyutlu parametreleri (norm katmanları gibi): öğrenme hızı 2e-4, ağırlık azaltma 0.
  - Öğrenme hızı planı: adımların ilk %3'ünde doğrusal ısınma, sonra kosinüsle tepe değerin %10'una iniş.
  - Ağırlıklar fp32 tutulur, hesap bf16 autocast ile yapılır.
  - `torch.compile` kullan; hata verirse derlemesiz devam et.
- **Yalnızca D kollarında:** Adımların ilk %10'unda gövde donuk, yalnızca gömmeler öğrenir.
- **Kayıt ve ölçüm:**
  - Her %5 adımda bir, 200 Türkçe ve 100 İngilizce sınav belgesinde BPB ölç ve `log.jsonl` dosyasına yaz.
  - `egitim_bilgi.json` dosyasına okunan Türkçe ve İngilizce MB, parça sayısı ve adım sayısını yaz.
- **Beklenen değerler:**
  - B: 239,5 milyon parça, 7.309 adım, A100'de yaklaşık 83 dakika.
  - D-eşit metin: 106,7 milyon parça, 3.256 adım.
  - D-eşit hesap: 1.137 MB Türkçe.
  - Bütün koşular toplamı yaklaşık 14 A100 saati.

## 4. Değerlendirme

- **Puanlayıcı:** Verilen bağlam ve devam için devam parçalarının toplam log-olasılığını hesaplar.
  - Her girdi eos işaretiyle başlar, çünkü model eğitimde belgelere bu işaretin ardından başladı. bos ile başlatmak, Bilge sözlüğünde eğitimde hiç görülmemiş bir parça demektir. Bu hata ilk sürümde yaşandı ve sonuçlar düzeltildi.
  - Belleği korumak için yalnızca devam parçalarını tahmin eden konumları sözlük katmanından geçir.
- **BPB:**
  - Her sınav belgesini en fazla yaklaşık 3000 karakterde, son boşluktan kes.
  - BPB = toplam bit (−log₂ olasılık) / toplam UTF-8 bayt.
  - Türkçe 1000 belge, İngilizce 500 belge.
- **Çoktan seçmeli testler:**
  - Bağlam biçimi: `"Soru: ...\nCevap:"`; İngilizcede `"Question: ...\nAnswer:"`. Belebele'de bağlamın başına okuma parçası eklenir.
  - Her seçeneğin başına bir boşluk koy.
  - Ana ölçü `acc_norm`: seçeneğin log-olasılığını bayt uzunluğuna böl, en yüksek puanlı seçenek modelin cevabıdır.
  - Soru sayıları: HellaSwag-TR 1.554, ARC 1.172, PIQA 1.838, Belebele 900. ARC, PIQA ve Belebele İngilizce olarak da ölçülür.
- **TurBLiMP:**
  - İki cümlesi birebir aynı olan 20 çifti at.
  - Ham skor yanıltıcı: kısa cümle doğal olarak daha yüksek olasılık alır.
  - Ana ölçü uzunluk-eşit skor: yalnızca iki cümlesi aynı bayt uzunluğunda olan çiftleri al, en az 100 çifti olan olguları tut (7 olgu, 4.680 çift). Önce her olgunun doğruluk oranını, sonra olguların ortalamasını hesapla.
- **Sonuç dosyası:** Her ölçüm, toplam skorun yanında soru başına sonucu (`ornek`) ve gerekirse ağırlığı (`agirlik`) saklar. Sonuçlar `results/<kol>[_s<tohum>].json` dosyasına yazılır.
- **Beklenen A sonuçları** (orijinal SmolLM2):
  - BPB: Türkçe 1,774, İngilizce 0,778.
  - TurBLiMP: 0,525.
  - HellaSwag-TR: 0,338.
  - ARC: Türkçe 0,255, İngilizce 0,369.
  - PIQA: Türkçe 0,506, İngilizce 0,725.
  - Belebele: Türkçe 0,311, İngilizce 0,400.

## 5. İstatistik ve tablolar

- **Eşleşik bootstrap:**
  - İki kolun aynı sorulardaki puan farkları alınır; üç tohumlu kollarda önce ortak tohumların ortalaması.
  - Sorular 2000 kez geri koymalı örneklenir, ağırlıklı ortalama fark hesaplanır.
  - Sonuç olarak fark, %95 aralık ve iki yönlü p verilir.
  - Aralık 0'ı içermiyorsa fark anlamlıdır.
- **Karşılaştırmalar:**
  - B ↔ D-eşit metin
  - B ↔ D-eşit hesap (ana iddia)
  - B ↔ D-tekrar
  - D-tekrar ↔ D-eşit hesap
  - D-rastgele ↔ D-eşit hesap
  - D-FOCUS ↔ D-eşit hesap
  - B ↔ D-rastgele
  - B ↔ D-FOCUS

  Toplam 8 karşılaştırma × 10 ölçüm = 80 test. Çoklu test uyarısını defterde ve makalede yaz.
- **Kaydedilecekler:** `ozet_tablosu.csv` (ortalama ± tohum sapması), `karsilastirmalar.csv`, `egitim_maliyeti.csv`, `egriler.png` (aynı metin, aynı hesap ve İngilizce unutma eğrileri).
- **Beklenen ana sonuç** (3 tohum ortalaması):

  | Ölçüm | B | D-eşit hesap |
  |---|---|---|
  | BPB TR | 1,082 | 1,015 |
  | TurBLiMP | 0,874 | 0,886 |
  | HellaSwag-TR | 0,404 | 0,467 |
  | ARC-TR | 0,234 | 0,289 |
  | PIQA-TR | 0,551 | 0,592 |
  | Belebele-TR | 0,293 | 0,323 |
  | BPB EN | 1,050 | 0,924 |

  Altı Türkçe farkın hepsi anlamlı; en büyük p değeri 0,025.
- **Kontrol kollarında beklenen:**
  - D-rastgele hiçbir Türkçe ölçümde B'den farklı değil, ama İngilizceyi daha iyi koruyor.
  - D-FOCUS, Bilge kolu ile rastgele kol arasında kalıyor.
  - D-tekrar, altı Türkçe ölçümün beşinde B'den iyi.

## 6. Yayın

Yalnızca kullanıcı onay verirse yap. Yüklemeleri kullanıcı kendisi çalıştırır.

- **Bir betik yaz.** Betik eğitilmiş modellerden Hugging Face klasörleri üretir. Ham kayıtlar doğrudan yüklenemez:
  - Belirteçleyici, girdilerin başına eğitimdeki başlangıç parçasını koymalı: Bilge türevlerinde eos (1), SmolLM2'de `<|endoftext|>` (0).
  - transformers 4.x ile yüklenebilmesi için şu düzeltmeler gerekir: `TokenizersBackend` sınıfını `PreTrainedTokenizerFast` yap; `extra_special_tokens` listesini `additional_special_tokens` yap; `backend`, `is_local` ve `local_files_only` anahtarlarını sil.
  - Model ayarlarında ve üretim ayarlarında `bos_token_id` değerini başlangıç parçasının numarası yap.
- **Lisans ve ad kuralları:**
  - Kod MIT lisanslı.
  - Baseline model Apache-2.0.
  - Bilge türevleri `bilge-community-1.0` lisanslı ve şu kurallara uymalı:
    - Model adı kullanıcının kendi adıyla başlar. "Bilge" yalnızca ikinci sırada geçebilir; asla `Bilge-` önekiyle başlamaz.
    - Model kartında "Built with Bilge" + https://bilge.gov.tr/license açıkça görünür.
    - TÜBİTAK'ın onayladığı ima edilmez.
    - Bilge'nin LICENSE ve NOTICE dosyaları ve değiştirilen dosyaların listesi pakete eklenir.
- **Depoya girecekler:** defter, `results/`, yayın betiği, model kartları, README, LICENSE.
- **Depoya girmeyecekler:** modeller, veri, önbellekler, token.

## Çalışma kuralları

- Saatler süren Colab koşularından önce kullanıcıya sor. Önce 2 MB'lık kısa bir deneme koşusu ekle.
- Her sayıyı sonuç dosyasından al; hiçbir sayıyı ezberden yazma.
- İddiaları sonuçların desteklediği kadar güçlü yaz:
  - ARC-TR ve Belebele-TR şans düzeyine yakın.
  - Eşit metinde TurBLiMP'te B önde.
  - "Bilge > FOCUS > rastgele" sıralaması yalnızca BPB, HellaSwag-TR ve ARC-TR'de geçerli.
