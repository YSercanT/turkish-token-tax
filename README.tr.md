# Turkish Token Tax: Türkçenin token vergisi

[English](README.md) | **[Demoyu dene](https://ysercant.github.io/turkish-token-tax/)**

Dil modelleri metni token denen parçalar hâlinde okur. API'ler token başına ücret alır, bağlam penceresi de token ile ölçülür. Bu proje, aynı metnin Türkçede İngilizceye göre kaç kat token tuttuğunu 13 tokenizer üzerinde ölçüyor.

**GPT-4o'da Türkçe, İngilizcenin 1,43 katı token tutuyor.** Mistral 7B'de bu 2,22 kata çıkıyor. Yalnızca Türkçe için eğitilmiş tokenizer'larda ise Türkçe, İngilizceden daha az token tutuyor.

![Her tokenizer için Türkçe/İngilizce token oranı](results/figures/token_ratio.png)

## Bulgular

**Vergi Türkçeden değil, tokenizer'dan geliyor.** Türkçe bir tokenizer'da Türkçe, benzer bir İngilizce tokenizer'daki İngilizceyle aşağı yukarı aynı sayıda token tutuyor: BERTurk'te BERT'e göre %0,6, TURNA'da T5'e göre %8,5 daha az. Her çiftte algoritma aynı, sözlük boyutu benzer.

**Büyük sözlük tek başına işe yaramıyor.** Sözlük boyutuyla Türkçe token sayısı arasında neredeyse hiç ilişki yok (sıra korelasyonu +0,09). Önemli olan, sözlüğün ne kadarının Türkçeye yaradığı. TURNA'nın 32 bin, GPT-4o'nun 200 bin token'ı var, ama Türkçe metinde TURNA 7.888, GPT-4o yalnızca 5.134 farklı token kullanıyor.

**Türkçe kelimeler daha çok parçalanıyor.** GPT-4o, Türkçe kelimelerin %29'unu üç ya da daha fazla token'a bölüyor. İngilizcede bu oran %2,3. Her dil kendi tokenizer'ını kullandığında ise aynı uzunluktaki kelimeler yaklaşık aynı sıklıkta bölünüyor:

![Kelime uzunluğuna göre üç ya da daha fazla token'a bölünen kelimelerin oranı](results/figures/word_length.png)

**Ücrete etkisi.** GPT-4o'da İngilizcesi 10 dolar tutan içeriğin Türkçesi 14,31 dolar tutuyor ve bağlam penceresine bu içeriğin yalnızca %70'i kadarı sığıyor. Bu hesap, iki dilde de aynı içeriğin olduğunu varsayıyor.

## Sonuçlar

| Tokenizer | Türkçe token | İngilizce token | Türkçe / İngilizce | 3+ token'a bölünen Türkçe kelimeler |
|---|--:|--:|--:|--:|
| TURNA | 27.117 | 47.953 | 0,57× | %8 |
| BERTurk | 27.499 | 47.336 | 0,58× | %9 |
| Turkcell | 31.904 | 30.896 | 1,03× | %18 |
| XLM-R | 31.862 | 30.661 | 1,04× | %16 |
| Gemma 3 | 37.159 | 27.114 | 1,37× | %26 |
| Llama 3.1 | 38.112 | 27.171 | 1,40× | %28 |
| GPT-4o | 38.458 | 26.873 | 1,43× | %29 |
| Mistral Nemo | 41.510 | 27.827 | 1,49× | %35 |
| Qwen 3 | 44.863 | 27.621 | 1,62× | %41 |
| GPT-4 | 52.222 | 27.182 | 1,92× | %54 |
| Phi-4 | 52.222 | 27.182 | 1,92× | %54 |
| DeepSeek V3 | 55.184 | 27.041 | 2,04× | %58 |
| Mistral 7B | 66.511 | 29.997 | 2,22× | %70 |

GPT-4 ve Phi-4 bu metinde birebir aynı sayıları veriyor. Bütün sayılar [results.json](results/results.json) dosyasında.

## Yöntem

- **Veri:** FLORES-200 `devtest` kümesinden, profesyonel çevirmenlerin çevirdiği 1.012 cümle çifti.
- **Oran:** toplam Türkçe token sayısı bölü toplam İngilizce token sayısı.
- Modellerin metnin başına ve sonuna eklediği **özel token'lar** sayılmıyor.
- **Demo** tarayıcıda çalışıyor. Sunduğu 12 tokenizer'ın hepsinde sayılar Python ölçümleriyle karşılaştırıldı.

**Sınırlar:** FLORES haber ve ansiklopedi tarzı metinlerden oluşuyor, sohbet ya da kod farklı sonuç verebilir. Claude ve Gemini gibi kapalı tokenizer'lar dahil değil. Az token, daha iyi model demek de değil: bu proje kaliteyi değil maliyeti ölçüyor.

## Kendin çalıştır

Python 3.10 ya da üstü:

```bash
git clone https://github.com/YsercanT/turkish-token-tax.git
cd turkish-token-tax
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/compute_results.py   # ilk çalıştırmada veriyi ve tokenizer'ları indirir
python scripts/make_figures.py
pytest
```

Demo için Node 20 ya da üstü:

```bash
cd web
npm install
npm run dev
```

Notebook'lar çalışmayı adım adım anlatıyor (İngilizce):

1. [İlk bakış](notebooks/01_first_look.ipynb)
2. [Bütün tokenizer'lar](notebooks/02_all_tokenizers.ipynb)
3. [Kelimelerin bölünmesi](notebooks/03_word_splitting.ipynb)
4. [Maliyet ve bağlam](notebooks/04_cost_and_context.ipynb)

## Lisans

Kod [MIT lisansı](LICENSE) altında. FLORES-200 ve tokenizer'lar kendi lisanslarına tabi.
