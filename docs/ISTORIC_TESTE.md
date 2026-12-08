# Istoricul testelor

Toate testele au rulat pe documente **fictive** (fără date reale). Măsurat: câte entități din „ground truth" au fost găsite (recall), câte au fost ratate și câte au apărut în plus.

## 1. Alegerea motorului NER (benchmark `bench_ner`)

Configurații comparate, toate cu regex-urile românești (CNP, IBAN, telefon, card, CI, email) peste NER:

- A: Presidio + spaCy `ro_core_news_lg`
- B: Presidio + BERT (`bert-base-romanian-ner`)
- C: Presidio + OpenMed
- D: OpenMed singur
- E: spaCy + BERT împreună
- F: spaCy + BERT + OpenMed

### Pe scanări (OCR, 24 entități localizate în text)

Ieșire OXR (document `fictiv.pdf`, 2 pagini):
- A spaCy: 20/24 (ratate 4, în plus 0)
- **B BERT: 23/24** (ratate 1, în plus 2, 0,36 s)
- C OpenMed+Presidio: 16/24 (ratate 8)
- D OpenMed singur: 14/24 (ratate 10, 43 s)
- E spaCy+BERT: 23/24 (la fel ca B)
- F toate: 23/24 (59 s; OpenMed nu adaugă nimic)

Ieșire Tesseract (același document):
- A spaCy: 19/24
- **B BERT: 23/24** (ratate 1, în plus 4)
- C OpenMed+Presidio: 15/24
- D OpenMed singur: 15/24
- E spaCy+BERT: 23/24
- F toate: 23/24 (68 s)

### Pe text curat (5 paragrafe fictive, 33 entități)

- A spaCy: 25/33 (ratate: toate cele 4 date, 2 adrese, 1 organizație, 1 CNP)
- **B BERT: 32/33** (singura ratare: un CNP cu cifră de control greșită; în plus 0)
- C OpenMed+Presidio: 17/33
- D OpenMed singur: 16/33 (a ratat chiar și un IBAN și un CNP valid)
- E spaCy+BERT: 32/33
- F toate: 32/33 (50 s)

### Concluzii

- BERT românesc (RONEC) este de departe cel mai bun: 23/24 pe scanări, 32/33 pe text curat, rapid (sub 1 s pe pagină).
- spaCy `ro_core_news_lg` este mai slab (rata toate datele calendaristice și o parte din adrese/organizații) și nu adaugă nimic peste BERT.
- OpenMed este mult mai slab pe română (locații 2/8, organizații 0/4, date 0/4 pe text curat) și de zeci de ori mai lent; combinat cu BERT nu îmbunătățește rezultatul.
- Din OpenMed s-a păstrat doar ideea de validare: CNP strict (dată reală, județ valid, număr de ordine ≠ 000), context pentru telefon/CNP și recunoașterea adreselor și a codului poștal (regex în `recognizers.py`). Dependența de OpenMed a fost eliminată.
- Presidio + BERT + regex a fost ales ca motor final.

## 2. OXR vs. Tesseract (citirea documentului)

Același document fictiv, 25 de elemente (inclusiv ștampilă și semnătură):
- **OXR (layout + MLX): 24/25 găsite**, 24 s în total. Singura ratare: o dată scrisă „5 januarie 2026" (citită greșit de OCR).
- Tesseract (ron+eng): 20/25 găsite, 8,4 s. A ratat 3 nume/locuri citite greșit, ștampila și semnătura (nu detectează blocuri nețextuale).
- OXR e mai lent, dar mai precis și recunoaște structura (titluri, ștampile, imagini); a fost păstrat ca singur motor de citire.

## 3. Limite cunoscute

- Ratate rămase: „Cluj-Napoca" ca locație (apare în „Primăria Cluj-Napoca" și e prins ca organizație) și CNP-uri cu cifră de control greșită când lipsește contextul.
- În plus (fals pozitive): date în antet/subsol (ex. `03.11.2026`) și cuvinte din titluri scrise cu majuscule, când sunt luate drept organizație.
- OXR nu citește tabelele ca tabele (le dă ca text simplu).
- Ordinea de citire e aproximativă (sus→jos, stânga→dreapta), nu reală pe coloane.
- Casetele cuvintelor din OXR sunt aliniate din pixeli: `exact`, `ranked` sau `proportional` (mai puțin precisă).

## 4. Ajustări ulterioare (după teste pe un document real al utilizatorului)

- Telefon cu cuvânt de context („telefon", „tel", „mobil"…) acceptă orice număr de 10 cifre care începe cu 0 (ex. `0987…`), nu doar prefixe românești valide.
- Câmpuri de formular („Nume: …", „Prenume: …", „Nume și prenume: …") sunt recunoscute ca persoană chiar dacă BERT nu le prinde singure.
- O entitate NER nu mai traversează linii noi (înainte, „Batran\n\nMircea" ieșea ca un singur nume și era pierdut la suprapunerea cu emailul de pe linia următoare).
- „data de 01.12.2026" se anonimizează doar ca dată (fără „data de").
- Verificate manual pe cele 5 paragrafe de text curat: rezultatele rămân aceleași, cu excepția CNP-ului cu cifră de control greșită, care rămâne o limită cunoscută (apare ca `<CARD>`).

## 5. Text înclinat: îndreptare (deskew) înainte de OXR

Teste: 7 pagini fictive (dreaptă, rotită 2°/−3,5°/5°, înclinare locală, primele rânduri înclinate separat), 15 entități fiecare, poziții adevărate cunoscute (`experiments/bench.py`), plus documentul real „Adobe Scan" (3 rânduri de sus înclinate diferit, sublinieri roșii de corectură).

**Fără îndreptare (OXR vechi)**
- Pozițiile casetelor corecte: 27/90 pe 6 pagini (3/15 pe orice pagină înclinată); citire 0,88; pe pagina de 5°: 21 entități false, citire 0,72.
- Documentul real: primele 2 rânduri lipseau complet (un filtru arunca blocul de 3 rânduri dacă modelul mai desena în el o casetă duplicat), casetele acopereau 2 rânduri odată.

**Cu îndreptare + corecturi**
- Pagini fictive: entități găsite 14–15/15, citire 0,98–0,99, poziții corecte 12–14/15 (9/15 la primele rânduri înclinate separat: limită rămasă).
- Documentul real: se găsesc „Mircea cel Batran", „Arad" ×2, adresa, email, telefon, nume, dată; casetele cad pe cuvintele corecte.

**Corecturi făcute**
- `oxr.py`: un bloc text mare care conține blocuri mici se aruncă doar dacă cele mici îi acoperă ≥60%; altfel se păstrează cel mare (nu se mai pierd rânduri).
- `common.align_words`: se ignoră sublinierile roșii ondulate și zona de jos a rândului la căutarea golurilor dintre cuvinte; blocurile cu mai multe rânduri distribuie cuvintele pe rânduri (mod `ranked-line`), nu pe tot blocul.
- `deskew.py`: unghi global, apoi unghi pe rând (ancore la rândurile lungi, interpolate pe verticală).

**Rămase**: CNP invalid („1234567890") și seria CI „AR 1234567" nu sunt recunoscute; înclinări locale puternice (rânduri vecine cu unghiuri foarte diferite) nu sunt rezolvate complet; tăierea în blocuri după `segmentation.py` nu a fost portată (blocurile din layout au fost suficiente după îndreptare).
