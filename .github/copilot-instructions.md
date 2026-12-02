DEĞİŞMEZ KURALLAR
1. Kodda, yorumlarda, README'de, not defterinde ve commit mesajlarında yapay zekâ, Copilot ya da herhangi bir araç atfı, imza veya "generated with" ifadesi OLMAYACAK. Commit mesajlarına Co-Authored-By satırı EKLEME. (Cloud agent'ın otomatik eklediği yazarlık metadata'sı squash-merge aşamasında temizlenecek; sen kendi mesajlarına hiçbir şey ekleme.) İstisna: platformun commit imzası için zorunlu kıldığı 'Co-authored-by: copilot-swe-agent[bot]' satırı eklenebilir; başka hiçbir atıf satırı eklenmez.
2. Gerçek veriyle ilgili HİÇBİR sayı uydurma ya da tahmin etme. Gerçek sayılar yalnızca Colab koşusunun ürettiği dosyalardan gelecek.
3. Veri kümesinin README'sinde veya event_info dosyalarında yazmayan bir anlamı (ör. bir status_type_id değerinin ne demek olduğu) varsayma. Bilinmiyorsa "belgede yok" yaz.
4. Belirsiz bir tasarım kararıyla karşılaşırsan karar verme; seçenekleri raporla.
5. Kod ve yorumlar İngilizce; PR açıklamasındaki RAPOR Türkçe.
6. Ham veri ve Parquet dosyaları depoya girmeyecek (.gitignore).
7. Sabit tohumlar, sabitlenmiş paket sürümleri, YAML yapılandırma; yollar koda gömülmez.
