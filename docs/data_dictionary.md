# Data Dictionary — Retail Replenishment Contact Routing

This document describes all columns in [train.csv](../data/train.csv) and [test_features.csv](../data/test_features.csv). The dataset has been artificially generated to reflect realistic retail supply-chain data. All dates use ISO-8601 `YYYY-MM-DD` format (`2099-12-31` indicates an evergreen agreement), and missing values are represented as empty cells (`NULL` / `NaN`).

## Identifiers and Target

The table below describes the row identifier and the target label.

| Column | Type | Nullable | Description |
| --- | --- | --- | --- |
| `row_id` | String | No | Unique record identifier (`TR_000001`..`TR_064053` in train, `TE_000001`..`TE_015944` in test). Not a predictive feature. |
| `contact` | Categorical (16 classes) | No | **Prediction target** (`CONTACT_01`..`CONTACT_16`): responsible merchandising/replenishment contact. Present only in `train.csv`. |

## Distributor and Commercial Agreement Features

The table below lists attributes describing the wholesale distributor, supply agreement, and regional distribution offices.

| Column | Type | Nullable | Description |
| --- | --- | --- | --- |
| `is_new_launch_item` | Binary (`0`/`1`) | No | Indicates whether the SKU is supplied as a new seasonal launch item rather than ongoing core replenishment. |
| `has_framework_agreement` | Binary (`0`/`1`) | No | Indicates whether an active annual retail supply framework agreement exists for the SKU. |
| `distributor_id` | Categorical | No | Wholesale distributor / brand vendor identifier (`DIST_0001`..`DIST_0209`). |
| `distributor_hub_code` | Categorical | Yes (~99.5%) | Secondary dispatch hub code (`HUB_01`..`HUB_09`) when a distributor ships from multiple hubs. |
| `agreement_start_date` | Date (`YYYY-MM-DD`) | Yes (~3.4%) | Effective start date of the commercial supply agreement. |
| `agreement_end_date` | Date (`YYYY-MM-DD`) | No | Effective end date of the supply agreement (`2099-12-31` denotes an evergreen open-ended agreement). |
| `listing_entry_mode` | Categorical (4 values) | No | How the SKU sourcing record was created in the ERP: `AUTO_FEED`, `MANUAL`, `DIRECT_BUY`, or `VARIANT_SYNC`. |
| `is_cross_border_tariff` | Categorical (`YES`/`NO`) | Yes (~98.8%) | Indicates whether cross-border intercompany tariff pricing applies (`NULL` when not applicable, e.g., domestic distributors). |
| `buying_office_id` | Categorical | No | Regional buying office holding the commercial agreement (`DC_01`..`DC_16`, shared vocabulary with `distribution_center_id`). |
| `distribution_center_id` | Categorical | No | Receiving regional distribution center (`DC_01`..`DC_16`, shared vocabulary with `buying_office_id`). |

## SKU, Catalog, and Listing Features

The table below lists attributes describing the merchandise category, SKU variants, and catalog onboarding status.

| Column | Type | Nullable | Description |
| --- | --- | --- | --- |
| `product_category_id` | Categorical | No | Merchandise product category code (`CAT_01`..`CAT_20`). |
| `listing_doc_type` | Categorical (4 values) | No | Category of the primary SKU listing / onboarding document (`LISTING_A`..`LISTING_D`). |
| `is_regulated_goods` | Binary (`0`/`1`) | No | Indicates whether the SKU belongs to a regulated or specialized handling category (e.g., electronics or temperature-controlled goods). |
| `packaging_revision_no` | Integer | No | Latest packaging or specification revision number recorded for the SKU. |
| `assortment_edition_no` | Integer | No | Latest assortment edition / sequence number recorded for the SKU. |
| `style_variant_type` | Categorical (2 values) | No | Indicates whether the SKU is a base item (`CORE_SKU`) or a color/size variant (`COLOR_SIZE_VARIANT`). |
| `requires_custom_display` | Binary (`0`/`1`) | No | Manual flag indicating that custom point-of-sale display fixture tracking is active. |
| `sku_activation_date` | Date (`YYYY-MM-DD`) | No | Effective-from date of the latest SKU master catalog update. |
| `listing_effective_date` | Date (`YYYY-MM-DD`) | No | Effective-from date of the primary SKU listing document. |
| `onboarding_mode_code` | Categorical | Near-constant (`<0.01%` null in train; `0%` in test) | **Near-constant feature.** Always `MODE_A` across >99.99% of records (only 2 missing rows in `train.csv`, 0 in `test_features.csv`). |
| `buyer_review_code` | Categorical | Near-constant (`<0.01%` null in train; `0%` in test) | **Near-constant feature.** Always `REV_A` across >99.99% of records (only 2 missing rows in `train.csv`, 0 in `test_features.csv`). |
| `catalog_source_channel` | Categorical | Near-constant (`<0.01%` null in train; `0%` in test) | **Near-constant feature.** Always `CHN_A` across >99.99% of records (only 2 missing rows in `train.csv`, 0 in `test_features.csv`). |
| `sku_lifecycle_stage` | Categorical | No | Product lifecycle stage code (`LIFE_01`..`LIFE_21`). |

## Replenishment Wave, Quantities, and Compliance Milestones

The table below lists replenishment-wave metadata, order quantities, and optional catalog/compliance milestones.

| Column | Type | Nullable | Description |
| --- | --- | --- | --- |
| `assortment_wave_id` | Categorical | No | Seasonal assortment wave / replenishment drop identifier (`WAVE_0001`..`WAVE_0352`). |
| `store_delivery_date` | Date (`YYYY-MM-DD`) | No | Target delivery date for the replenishment wave to reach distribution/stores. |
| `wave_order_qty` | Numeric | No | Planned SKU order quantity in the replenishment wave. |
| `units_per_pack` | Numeric | No | Number of consumer units per retail pack / store display allocation. |
| `total_replenishment_qty` | Numeric | No | Total aggregated replenishment quantity across the wave. |
| `safety_stock_qty` | Numeric | Yes (~99.3%) | Optional safety-stock buffer quantity (`NULL` when no extra buffer is specified). |
| `is_international_drop` | Binary (`0`/`1`) | No | Flags waves designated for international or duty-free retail channels. |
| `is_flagship_collection` | Binary (`0`/`1`) | No | Flags waves belonging to the premium flagship retail collection. |
| `wave_lock_status` | Binary (`0`/`1`) | No | Indicates whether the replenishment wave lock-in workflow has started. |
| `wave_lock_date` | Date (`YYYY-MM-DD`) | Yes (~92.2%) | Date of the latest replenishment wave lock-in status update (`NULL` if not yet updated). |
| `catalog_approval_type` | Categorical | Yes (~0.2%) | Optional merchandising catalog sign-off milestone type (`APPROVAL_CATALOG` or `NULL`). |
| `catalog_approval_date` | Date (`YYYY-MM-DD`) | Yes (~0.2%) | Date of the merchandising catalog sign-off (`NULL` when absent). |
| `compliance_check_type` | Categorical | Yes (~16.3%) | Optional vendor packaging/compliance inspection type (`CHECK_STD_A`, `CHECK_STD_B`, or `NULL`). |
| `compliance_check_date` | Date (`YYYY-MM-DD`) | Yes (~16.3%) | Date of the vendor compliance inspection, always on or before `store_delivery_date` (`NULL` when absent). |
