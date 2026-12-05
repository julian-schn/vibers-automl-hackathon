# Datenübersicht – Retail Replenishment Contact Routing

> CRISP-DM Phase 2 (Data Understanding). Automatisch aus `data/*.csv` erzeugt, Befunde von Hand ergänzt. Stand: 2026-12-05.

## 1. Dateien

| Datei | Zeilen | Spalten | Größe | Inhalt |
|---|---:|---:|---:|---|
| `data/train.csv` | 64.053 | 39 | 16,0 MB | `row_id` + 37 Features + Ziel `contact` |
| `data/test_features.csv` | 15.944 | 38 | 3,8 MB | `row_id` + 37 Features, **ohne** `contact` |

- Eine Zeile = eine SKU in einer Nachschub-Welle (`assortment_wave_id`). Eine eindeutige SKU-ID gibt es **nicht**.
- `row_id`: `TR_000001`… (Train) bzw. `TE_000001`… (Test) – nur Schlüssel, kein Feature.
- Abgabe: `row_id,contact` mit genau 15.944 Zeilen.

## 2. Zielvariable `contact` (16 Klassen)

| Klasse | Anzahl | Anteil | Gruppe |
|---|---:|---:|---|
| `CONTACT_09` | 42.767 | 66,77 % | dominant |
| `CONTACT_13` | 10.646 | 16,62 % | dominant |
| `CONTACT_06` | 3.515 | 5,49 % | mittel |
| `CONTACT_16` | 3.422 | 5,34 % | mittel |
| `CONTACT_07` | 1.960 | 3,06 % | mittel |
| `CONTACT_14` | 406 | 0,63 % | selten |
| `CONTACT_02` | 370 | 0,58 % | selten |
| `CONTACT_05` | 311 | 0,49 % | selten |
| `CONTACT_04` | 308 | 0,48 % | selten |
| `CONTACT_11` | 104 | 0,16 % | selten |
| `CONTACT_15` | 59 | 0,09 % | sehr selten (<100) |
| `CONTACT_01` | 47 | 0,07 % | sehr selten (<100) |
| `CONTACT_10` | 40 | 0,06 % | sehr selten (<100) |
| `CONTACT_03` | 38 | 0,06 % | sehr selten (<100) |
| `CONTACT_08` | 31 | 0,05 % | sehr selten (<100) |
| `CONTACT_12` | 29 | 0,05 % | sehr selten (<100) |

Mehrheitsklasse allein: 66,8 % Accuracy, aber Macro-F1 ≈ 0,05. Die 11 seltenen Klassen (< 1 %) machen 11/16 der Macro-F1-Note aus.

## 3. Spalten (Schema)

Fehlwerte in Prozent. Werte/Bereich aus `train.csv`.

### Vertrag & Distributor

| Spalte | Typ | Fehlt Train | Fehlt Test | Eindeutige Werte | Werte / Bereich |
|---|---|---:|---:|---:|---|
| `is_new_launch_item` | Binär (0/1) | 0,0 % | 0,0 % | 2 | 1 = 99,6 % |
| `has_framework_agreement` | Binär (0/1) | 0,0 % | 0,0 % | 2 | 1 = 89,5 % |
| `distributor_id` | Kategorie | 0,0 % | 0,0 % | 206 | `DIST_0058` … (Top: `DIST_0058` 19 %) |
| `distributor_hub_code` | Kategorie | 99,5 % | 99,5 % | 9 | `HUB_01`…`HUB_09`, nur in 0,5 % der Zeilen gesetzt |
| `agreement_start_date` | Datum | 3,3 % | 3,5 % | 418 | 2011-08-28 … 2023-03-23 |
| `agreement_end_date` | Datum | 0,0 % | 0,0 % | 58 | 2012-11-19 … 2035-08-22, 10 % = 2099-12-31 |
| `listing_entry_mode` | Kategorie | 0,0 % | 0,0 % | 4 | `DIRECT_BUY` 91,8 %, `MANUAL` 5,4 %, `AUTO_FEED` 1,4 %, `VARIANT_SYNC` 1,4 % |
| `is_cross_border_tariff` | Kategorie | 98,8 % | 98,8 % | 2 | `YES` 0,8 %, `NO` 0,4 % |
| `buying_office_id` | Kategorie | 0,0 % | 0,0 % | 16 | `DC_08` … (Top: `DC_08` 24 %) |
| `distribution_center_id` | Kategorie | 0,0 % | 0,0 % | 10 | `DC_08` … (Top: `DC_08` 24 %) |

### SKU & Katalog

| Spalte | Typ | Fehlt Train | Fehlt Test | Eindeutige Werte | Werte / Bereich |
|---|---|---:|---:|---:|---|
| `product_category_id` | Kategorie | 0,0 % | 0,0 % | 20 | `CAT_10` … (Top: `CAT_10` 94 %) |
| `listing_doc_type` | Kategorie | 0,0 % | 0,0 % | 4 | `LISTING_B` 84,0 %, `LISTING_D` 11,9 %, `LISTING_C` 3,0 %, `LISTING_A` 1,1 % |
| `is_regulated_goods` | Binär (0/1) | 0,0 % | 0,0 % | 2 | 1 = 0,1 % |
| `packaging_revision_no` | Zahl | 0,0 % | 0,0 % | 27 | min 0 · median 4 · max 31 |
| `assortment_edition_no` | Zahl | 0,0 % | 0,0 % | 28 | min 0 · median 1 · max 92 |
| `style_variant_type` | Kategorie | 0,0 % | 0,0 % | 2 | `CORE_SKU` 98,4 %, `COLOR_SIZE_VARIANT` 1,6 % |
| `requires_custom_display` | Binär (0/1) | 0,0 % | 0,0 % | 2 | 1 = 0,1 % |
| `sku_activation_date` | Datum | 0,0 % | 0,0 % | 1370 | 2006-01-19 … 2021-07-22 |
| `listing_effective_date` | Datum | 0,0 % | 0,0 % | 1344 | 1993-10-01 … 2021-06-18 |
| `onboarding_mode_code` | Kategorie | <0,1 % | 0,0 % | 1 | `MODE_A` 100,0 % |
| `buyer_review_code` | Kategorie | <0,1 % | 0,0 % | 1 | `REV_A` 100,0 % |
| `catalog_source_channel` | Kategorie | <0,1 % | 0,0 % | 1 | `CHN_A` 100,0 % |
| `sku_lifecycle_stage` | Kategorie | 0,0 % | 0,0 % | 21 | `LIFE_02` … (Top: `LIFE_02` 44 %) |

### Wave, Mengen & Compliance

| Spalte | Typ | Fehlt Train | Fehlt Test | Eindeutige Werte | Werte / Bereich |
|---|---|---:|---:|---:|---|
| `assortment_wave_id` | Kategorie | 0,0 % | 0,0 % | 352 | `WAVE_0012` … (Top: `WAVE_0012` 3 %) |
| `store_delivery_date` | Datum | 0,0 % | 0,0 % | 221 | 2019-03-28 … 2021-12-02 |
| `wave_order_qty` | Zahl | 0,0 % | 0,0 % | 234 | min 0 · median 5 · max 720 |
| `units_per_pack` | Zahl | 0,0 % | 0,0 % | 234 | min 0 · median 5 · max 720 |
| `total_replenishment_qty` | Zahl | 0,0 % | 0,0 % | 234 | min 0 · median 5 · max 720 |
| `safety_stock_qty` | Zahl | 99,4 % | 99,3 % | 16 | min 1 · median 2 · max 30 |
| `is_international_drop` | Binär (0/1) | 0,0 % | 0,0 % | 2 | 1 = 26,3 % |
| `is_flagship_collection` | Binär (0/1) | 0,0 % | 0,0 % | 2 | 1 = 16,7 % |
| `wave_lock_status` | Binär (0/1) | 0,0 % | 0,0 % | 2 | 1 = 7,8 % |
| `wave_lock_date` | Datum | 92,2 % | 92,1 % | 10 | 2020-10-19 … 2021-07-21 |
| `catalog_approval_type` | Kategorie | 0,2 % | 0,2 % | 1 | `APPROVAL_CATALOG` 99,8 % |
| `catalog_approval_date` | Datum | 0,2 % | 0,2 % | 1100 | 2007-02-15 … 2021-06-24 |
| `compliance_check_type` | Kategorie | 16,2 % | 16,7 % | 2 | `CHECK_STD_B` 45,0 %, `CHECK_STD_A` 38,8 % |
| `compliance_check_date` | Datum | 16,2 % | 16,7 % | 801 | 1993-08-22 … 2021-11-07 |

## 4. Beispielzeilen (`train.csv`, transponiert)

| Spalte | Zeile 1 | Zeile 2 | Zeile 3 |
|---|---|---|---|
| `row_id` | `TR_000001` | `TR_000002` | `TR_000003` |
| `is_new_launch_item` | `1` | `1` | `1` |
| `has_framework_agreement` | `1` | `1` | `1` |
| `distributor_id` | `DIST_0018` | `DIST_0089` | `DIST_0046` |
| `distributor_hub_code` | *leer* | *leer* | *leer* |
| `product_category_id` | `CAT_10` | `CAT_10` | `CAT_10` |
| `catalog_approval_type` | `APPROVAL_CATALOG` | `APPROVAL_CATALOG` | `APPROVAL_CATALOG` |
| `catalog_approval_date` | `2018-08-04` | `2017-10-20` | `2019-02-10` |
| `compliance_check_type` | `CHECK_STD_B` | `CHECK_STD_B` | `CHECK_STD_B` |
| `compliance_check_date` | `2019-04-03` | `2018-04-06` | `2020-03-04` |
| `store_delivery_date` | `2021-06-25` | `2021-07-09` | `2021-04-03` |
| `listing_doc_type` | `LISTING_B` | `LISTING_B` | `LISTING_B` |
| `is_regulated_goods` | `0` | `0` | `0` |
| `wave_order_qty` | `139` | `2` | `14` |
| `units_per_pack` | `139` | `2` | `14` |
| `total_replenishment_qty` | `139` | `2` | `14` |
| `safety_stock_qty` | *leer* | *leer* | *leer* |
| `agreement_start_date` | `2019-08-25` | `2019-08-28` | `2020-08-24` |
| `agreement_end_date` | `2024-08-21` | `2027-08-22` | `2026-08-21` |
| `listing_entry_mode` | `DIRECT_BUY` | `DIRECT_BUY` | `DIRECT_BUY` |
| `is_cross_border_tariff` | *leer* | *leer* | *leer* |
| `packaging_revision_no` | `3` | `8` | `6` |
| `assortment_edition_no` | `1` | `1` | `1` |
| `style_variant_type` | `CORE_SKU` | `CORE_SKU` | `CORE_SKU` |
| `requires_custom_display` | `0` | `0` | `0` |
| `sku_activation_date` | `2017-07-28` | `2019-08-30` | `2018-02-01` |
| `listing_effective_date` | `2017-07-28` | `2016-07-29` | `2018-02-01` |
| `onboarding_mode_code` | `MODE_A` | `MODE_A` | `MODE_A` |
| `buyer_review_code` | `REV_A` | `REV_A` | `REV_A` |
| `catalog_source_channel` | `CHN_A` | `CHN_A` | `CHN_A` |
| `buying_office_id` | `DC_14` | `DC_02` | `DC_12` |
| `distribution_center_id` | `DC_14` | `DC_02` | `DC_12` |
| `assortment_wave_id` | `WAVE_0059` | `WAVE_0153` | `WAVE_0064` |
| `is_international_drop` | `0` | `0` | `1` |
| `is_flagship_collection` | `0` | `0` | `1` |
| `wave_lock_status` | `0` | `0` | `0` |
| `wave_lock_date` | *leer* | *leer* | *leer* |
| `sku_lifecycle_stage` | `LIFE_02` | `LIFE_02` | `LIFE_02` |
| `contact` | `CONTACT_13` | `CONTACT_09` | `CONTACT_09` |

## 5. Zusammenhänge und Auffälligkeiten

| Befund | Wert | Konsequenz |
|---|---|---|
| Konstante Spalten: `onboarding_mode_code`, `buyer_review_code`, `catalog_source_channel`, `catalog_approval_type` | je 1 Wert | weglassen (`catalog_approval_type`: nur Fehlt-Flag behalten) |
| `wave_order_qty` = `units_per_pack` | 100 % der Zeilen | redundant, eine Spalte reicht |
| … = `total_replenishment_qty` | 99,4 % der Zeilen | Abweichung als Flag |
| `buying_office_id` = `distribution_center_id` | 98,4 % der Zeilen | Flag „Büro ≠ DC“ |
| `assortment_wave_id` → genau ein `store_delivery_date` | 100 % | redundant zueinander |
| Mehrheitsklasse je Wave vorhergesagt | 92,3 % Accuracy | stärkstes Einzel-Feature, Encoding nur out-of-fold |
| Test-Zeilen, deren Wave im Train vorkommt | 100,0 % | Waves sind Train/Test-übergreifend |
| Test-Zeilen, deren Distributor im Train vorkommt | 99,98 % | kaum unbekannte Kategorien |
| `compliance_check_date` ≤ `store_delivery_date` | laut Data Dictionary immer | Vorlaufzeit als Feature |
| `agreement_end_date` = 2099-12-31 | unbefristeter Vertrag | eigenes Flag |

### Seltene Klassen: wo sie vorkommen

| Klasse | n | Anzahl Waves | Häufigste Kategorie | `is_new_launch_item` = 0 |
|---|---:|---:|---|---:|
| `CONTACT_14` | 406 | 25 | `CAT_10` (98 %) | 0 % |
| `CONTACT_02` | 370 | 45 | `CAT_10` (93 %) | 1 % |
| `CONTACT_05` | 311 | 41 | `CAT_10` (56 %) | 17 % |
| `CONTACT_04` | 308 | 1 | `CAT_10` (100 %) | 47 % |
| `CONTACT_11` | 104 | 81 | `CAT_02` (100 %) | 0 % |
| `CONTACT_15` | 59 | 2 | `CAT_10` (98 %) | 0 % |
| `CONTACT_01` | 47 | 1 | `CAT_10` (100 %) | 0 % |
| `CONTACT_10` | 40 | 20 | `CAT_10` (45 %) | 0 % |
| `CONTACT_03` | 38 | 14 | `CAT_10` (100 %) | 13 % |
| `CONTACT_08` | 31 | 9 | `CAT_10` (45 %) | 0 % |
| `CONTACT_12` | 29 | 6 | `CAT_10` (79 %) | 21 % |

⚠️ `CONTACT_04` und `CONTACT_01` liegen jeweils komplett in **einer** Wave. Eine CV gruppiert nach `assortment_wave_id` (Vorgabe in `AGENTS.md`) würde diese Klassen im jeweiligen Validierungs-Fold nie im Training sehen – mit dem Team abstimmen, ob stattdessen stratifizierte K-Fold (ggf. zusätzlich) genutzt wird.

## 6. Fehlwerte mit Signal

| Spalte | Fehlt | Bedeutung laut Data Dictionary |
|---|---:|---|
| `distributor_hub_code` | 99,5 % | nur bei Distributoren mit mehreren Hubs gesetzt |
| `is_cross_border_tariff` | 98,8 % | leer = nicht anwendbar (z. B. inländisch) |
| `safety_stock_qty` | 99,4 % | leer = kein Sicherheitsbestand |
| `wave_lock_date` | 92,2 % | leer = Lock-Status noch nicht aktualisiert |
| `compliance_check_type` | 16,2 % | leer = keine Compliance-Prüfung |
| `agreement_start_date` | 3,3 % | Startdatum unbekannt |
| `catalog_approval_date` | 0,2 % | keine Katalog-Freigabe |

Fehlen ist hier Information: Fehlt-Flags anlegen, **bevor** imputiert wird.
