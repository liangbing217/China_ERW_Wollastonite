# Non-visual geospatial raster aggregation onto the 0.5-deg China cropland grid
# Outputs: data/inputs/raster_extract_0p5.csv
suppressPackageStartupMessages(library(terra))

root <- "E:/liangbing/PHD/Paper/China_ERW_Wollastonite"
dsum <- file.path(root, "data/inputs/raw_third_party")  # Place downloaded public third-party rasters here
out_csv <- file.path(root, "data/inputs/raster_extract_0p5.csv")

grid <- read.csv(file.path(root, "data/inputs/grid_master.csv"), stringsAsFactors = FALSE)
vg <- grid[grid$viable == TRUE | grid$viable == "True", ]
pts <- vect(vg[, c("lon", "lat")], geom = c("lon", "lat"), crs = "EPSG:4326")

# 0.5-deg China template aligned to grid_master centers (lon = 70.25..139.75, lat = 15.25..54.75)
tmpl <- rast(ext(70, 140, 15, 55), resolution = 0.5, crs = "EPSG:4326")
cell_ha_r <- cellSize(tmpl, unit = "ha")
res_df <- vg[, c("grid_id", "lon", "lat", "cropland_ha", "province", "region")]
res_df$cell_area_ha <- terra::extract(cell_ha_r, pts)[, 2]

cat(sprintf("Target viable grid cells: %d\n", nrow(res_df)))

# ------------------------------------------------------------------
# 1. HWSD v2.0 D1 (0-20 cm) area-weighted soil properties (60x60 = 0.5 deg)
# ------------------------------------------------------------------
cat("[1/6] Extracting HWSD v2.0 D1 soil properties...\n")
smu_tab <- read.csv(file.path(root, "data/inputs/hwsd2_d1_smu_lookup.csv"))
hwsd_cn <- crop(rast(file.path(dsum, "HWSD_v2.0/HWSD2.bil")), ext(70, 140, 15, 55))
smu_vals <- values(hwsd_cn, mat = FALSE)
idx <- match(smu_vals, smu_tab$HWSD2_SMU_ID)

for (col in c("CEC_SOIL", "BSAT", "BULK", "TCARBON_EQ", "ORG_CARBON", "CLAY", "ALUM_SAT", "PH_WATER")) {
  r_tmp <- hwsd_cn
  values(r_tmp) <- smu_tab[[col]][idx]
  r_05 <- aggregate(r_tmp, fact = 60, fun = "mean", na.rm = TRUE)
  res_df[[paste0("hwsd_", tolower(col))]] <- terra::extract(r_05, pts)[, 2]
}
rm(hwsd_cn, smu_vals, idx, r_tmp, r_05); gc()

# ------------------------------------------------------------------
# 2. Yu et al. (2022) ESSD 5 km China N fertilizer (2014-2018 5-yr mean)
# ------------------------------------------------------------------
cat("[2/6] Extracting Yu2022 5 km China N fertilizer (2014-2018)...\n")
yu_files <- file.path(dsum, "13_中国氮肥格点_Yu2022_5km", paste0("Nfer-", 2014:2018))
yu_stack <- rast(yu_files)
yu_stack <- ifel(yu_stack < 0 | yu_stack > 1000, 0, yu_stack)
yu_mean <- mean(yu_stack, na.rm = TRUE)
yu_mean <- ifel(is.na(yu_mean), 0, yu_mean)
# Project mean g N m-2 yr-1 to 0.5 deg (area-weighted average)
yu_05 <- project(yu_mean, tmpl, method = "average")
yu_g_m2 <- terra::extract(yu_05, pts)[, 2]
yu_g_m2[is.na(yu_g_m2)] <- 0
# 1 g/m2 * 1 ha (10000 m2) = 10 kg = 0.01 t
res_df$yu_nfer_g_m2_cell <- yu_g_m2
res_df$yu_nfer_t_yr <- yu_g_m2 * res_df$cell_area_ha * 0.01
res_df$yu_nfer_kg_ha_crop <- ifelse(res_df$cropland_ha > 0, res_df$yu_nfer_t_yr * 1000.0 / res_df$cropland_ha, NA)
cat(sprintf("  Yu2022 national total (2014-2018 mean on viable grids): %.2f Mt N/yr | area-wtd rate: %.1f kg N/ha\n",
            sum(res_df$yu_nfer_t_yr, na.rm = TRUE) / 1e6,
            sum(res_df$yu_nfer_t_yr, na.rm = TRUE) * 1000 / sum(res_df$cropland_ha, na.rm = TRUE)))

# ------------------------------------------------------------------
# 3. APRA500 (2019-2021) paddy rice distribution (500 m)
# ------------------------------------------------------------------
cat("[3/6] Extracting APRA500 paddy rice (2019-2021)...\n")
apra_fracs <- list()
for (yr in c(2019, 2020, 2021)) {
  r <- crop(rast(file.path(dsum, "14_中国水田分布_APRA500", sprintf("paddyRice%d.tif", yr))), ext(70, 140, 15, 55))
  rb <- ifel(is.na(r), 0, ifel(r > 0, 1, 0))
  r05 <- resample(rb, tmpl, method = "average")
  apra_fracs[[as.character(yr)]] <- terra::extract(r05, pts)[, 2]
}
res_df$apra_paddy_cell_frac_2021 <- pmax(0, ifelse(is.na(apra_fracs[["2021"]]), 0, apra_fracs[["2021"]]))
res_df$apra_paddy_cell_frac_1921 <- rowMeans(cbind(apra_fracs[["2019"]], apra_fracs[["2020"]], apra_fracs[["2021"]]), na.rm = TRUE)
res_df$apra_paddy_cell_frac_1921[is.na(res_df$apra_paddy_cell_frac_1921)] <- 0
res_df$apra_paddy_ha_2021 <- res_df$apra_paddy_cell_frac_2021 * res_df$cell_area_ha
res_df$apra_paddy_ha_1921 <- res_df$apra_paddy_cell_frac_1921 * res_df$cell_area_ha
cat(sprintf("  APRA500 2021 paddy total: %.2f Mha | 2019-2021 mean: %.2f Mha\n",
            sum(res_df$apra_paddy_ha_2021)/1e6, sum(res_df$apra_paddy_ha_1921)/1e6))

# ------------------------------------------------------------------
# 4. ChinaCropPhen1km (2017-2019) single/early vs late rice & growing duration
# ------------------------------------------------------------------
cat("[4/6] Extracting ChinaCropPhen1km rice phenology (2017-2019)...\n")
p15 <- file.path(dsum, "15_中国水稻物候与双季稻_ChinaCropPhen1km")
sr_frac_mat <- matrix(0, nrow = nrow(res_df), ncol = 3)
lr_frac_mat <- matrix(0, nrow = nrow(res_df), ncol = 3)
sr_dur_mat  <- matrix(NA_real_, nrow = nrow(res_df), ncol = 3)
lr_dur_mat  <- matrix(NA_real_, nrow = nrow(res_df), ncol = 3)
yrs15 <- c(2017, 2018, 2019)
for (i in seq_along(yrs15)) {
  yr <- yrs15[i]
  sr_tr <- rast(file.path(p15, sprintf("CHN_Rice(SR&ER)_TR_%d.tif", yr)))
  sr_ma <- rast(file.path(p15, sprintf("CHN_Rice(SR&ER)_MA_%d.tif", yr)))
  lr_tr <- rast(file.path(p15, sprintf("CHN_Rice(LR)_TR_%d.tif", yr)))
  lr_ma <- rast(file.path(p15, sprintf("CHN_Rice(LR)_MA_%d.tif", yr)))

  sr_ok <- (sr_tr > 10 & sr_tr < 365 & sr_ma > sr_tr & sr_ma <= 366)
  lr_ok <- (lr_tr > 10 & lr_tr < 365 & lr_ma > lr_tr & lr_ma <= 366)

  sr_f05 <- project(ifel(is.na(sr_ok), 0, as.numeric(sr_ok)), tmpl, method = "average")
  lr_f05 <- project(ifel(is.na(lr_ok), 0, as.numeric(lr_ok)), tmpl, method = "average")
  sr_frac_mat[, i] <- terra::extract(sr_f05, pts)[, 2]
  lr_frac_mat[, i] <- terra::extract(lr_f05, pts)[, 2]

  sr_dur <- ifel(sr_ok, sr_ma - sr_tr, NA)
  lr_dur <- ifel(lr_ok, lr_ma - lr_tr, NA)
  sr_dur_mat[, i] <- terra::extract(project(sr_dur, tmpl, method = "average"), pts)[, 2]
  lr_dur_mat[, i] <- terra::extract(project(lr_dur, tmpl, method = "average"), pts)[, 2]
}
res_df$phen_sr_er_cell_frac <- pmax(0, rowMeans(sr_frac_mat, na.rm = TRUE))
res_df$phen_lr_cell_frac    <- pmax(0, rowMeans(lr_frac_mat, na.rm = TRUE))
res_df$phen_double_rice_share <- ifelse(res_df$phen_sr_er_cell_frac > 1e-5,
                                        pmin(1.0, res_df$phen_lr_cell_frac / res_df$phen_sr_er_cell_frac), 0.0)
res_df$phen_sr_dur_days <- rowMeans(sr_dur_mat, na.rm = TRUE)
res_df$phen_lr_dur_days <- rowMeans(lr_dur_mat, na.rm = TRUE)
cat(sprintf("  ChinaCropPhen1km SR&ER area: %.2f Mha | LR (double rice) area: %.2f Mha\n",
            sum(res_df$phen_sr_er_cell_frac * res_df$cell_area_ha, na.rm=TRUE)/1e6,
            sum(res_df$phen_lr_cell_frac * res_df$cell_area_ha, na.rm=TRUE)/1e6))

# ------------------------------------------------------------------
# 5. CIrrMap250 (2018-2020) & IrriMap_CN (2019)
# ------------------------------------------------------------------
cat("[5/6] Extracting CIrrMap250 (2018-2020) & IrriMap_CN (2019)...\n")
p16c <- file.path(dsum, "16_中国灌溉农田_CIrrMap250_IrriMapCN/CIrrMap250")
cirr_list <- list()
for (yr in c(2018, 2019, 2020)) {
  r <- rast(file.path(p16c, sprintf("CIrrMap250_%d.tif", yr)))
  if (yr == 2020) {
    qs <- global(r, fun = function(x) quantile(x, probs = c(0, 0.5, 0.99, 1), na.rm = TRUE))
    cat("  CIrrMap250_2020 quantiles:", paste(round(unlist(qs), 3), collapse = ", "), "\n")
  }
  # CIrrMap250 values: binary 0/1 or fraction 0..100
  rb <- ifel(is.na(r), 0, ifel(r > 1, r / 100.0, ifel(r > 0, r, 0)))
  r05 <- resample(rb, tmpl, method = "average")
  cirr_list[[as.character(yr)]] <- terra::extract(r05, pts)[, 2]
}
res_df$cirr250_cell_frac_2020 <- pmax(0, ifelse(is.na(cirr_list[["2020"]]), 0, cirr_list[["2020"]]))
res_df$cirr250_cell_frac_1820 <- pmax(0, rowMeans(cbind(cirr_list[["2018"]], cirr_list[["2019"]], cirr_list[["2020"]]), na.rm = TRUE))
res_df$cirr250_ha_2020 <- res_df$cirr250_cell_frac_2020 * res_df$cell_area_ha
res_df$cirr250_ha_1820 <- res_df$cirr250_cell_frac_1820 * res_df$cell_area_ha

r_im <- rast(file.path(dsum, "16_中国灌溉农田_CIrrMap250_IrriMapCN/IrriMap_CN/2019.tif"))
qs_im <- global(r_im, fun = function(x) quantile(x, probs = c(0, 0.5, 0.99, 1), na.rm = TRUE))
cat("  IrriMap_CN_2019 quantiles:", paste(round(unlist(qs_im), 3), collapse = ", "), "\n")
rb_im <- ifel(is.na(r_im), 0, ifel(r_im > 1, r_im / 100.0, ifel(r_im > 0, r_im, 0)))
res_df$irrimap_cell_frac_2019 <- pmax(0, terra::extract(resample(rb_im, tmpl, method = "average"), pts)[, 2])
res_df$irrimap_cell_frac_2019[is.na(res_df$irrimap_cell_frac_2019)] <- 0
res_df$irrimap_ha_2019 <- res_df$irrimap_cell_frac_2019 * res_df$cell_area_ha
cat(sprintf("  CIrrMap250 2020 total: %.2f Mha | IrriMap_CN 2019 total: %.2f Mha\n",
            sum(res_df$cirr250_ha_2020)/1e6, sum(res_df$irrimap_ha_2019)/1e6))

# ------------------------------------------------------------------
# 6. MIRCA-OS v2 2020 (native 30-arcmin = 0.5 deg)
# ------------------------------------------------------------------
cat("[6/6] Extracting MIRCA-OS 2020 (30-arcmin)...\n")
p18 <- file.path(dsum, "18_灌溉雨养分区_MIRCA_OS_2020/extracted_2020")
r_mir_ir <- rast(file.path(p18, "Maximum Monthly Cropped Area Grids/2020/30-arcminute/MIRCA-OS_2020_ir_30arcmin_v2.tif"))
r_mir_rf <- rast(file.path(p18, "Maximum Monthly Cropped Area Grids/2020/30-arcminute/MIRCA-OS_2020_rf_30arcmin_v2.tif"))
v_ir <- terra::extract(r_mir_ir, pts)[, 2]; v_ir[is.na(v_ir) | v_ir < 0] <- 0
v_rf <- terra::extract(r_mir_rf, pts)[, 2]; v_rf[is.na(v_rf) | v_rf < 0] <- 0
res_df$mircaos2020_ir_raw <- v_ir
res_df$mircaos2020_rf_raw <- v_rf
res_df$mircaos2020_ir_frac <- ifelse((v_ir + v_rf) > 0, v_ir / (v_ir + v_rf), 0.0)

# Extract major 2020 crop harvested areas (ir + rf) for C4 crop Ca removal & C6 rice check
crop_dir <- file.path(p18, "20/30-arcminute")
crop_files <- list.files(crop_dir, pattern = "_2020_(ir|rf)_30arcmin_v2\\.tif$", full.names = TRUE)
crop_names <- unique(sub("^MIRCA-OS_(.*)_2020_(ir|rf)_30arcmin_v2\\.tif$", "\\1", basename(crop_files)))
for (cn in crop_names) {
  f_ir <- file.path(crop_dir, sprintf("MIRCA-OS_%s_2020_ir_30arcmin_v2.tif", cn))
  f_rf <- file.path(crop_dir, sprintf("MIRCA-OS_%s_2020_rf_30arcmin_v2.tif", cn))
  vi <- if (file.exists(f_ir)) terra::extract(rast(f_ir), pts)[, 2] else rep(0, nrow(res_df))
  vr <- if (file.exists(f_rf)) terra::extract(rast(f_rf), pts)[, 2] else rep(0, nrow(res_df))
  vi[is.na(vi) | vi < 0] <- 0
  vr[is.na(vr) | vr < 0] <- 0
  slug <- tolower(gsub("[^A-Za-z0-9]+", "_", cn))
  if (cn == "Rice") {
    res_df$mircaos2020_rice_ir_raw <- vi
    res_df$mircaos2020_rice_rf_raw <- vr
  }
  res_df[[paste0("mirca_ha_", slug)]] <- vi + vr
}
cat(sprintf("  MIRCA-OS 2020 sum ir=%.2f, rf=%.2f (mean ir share=%.1f%%)\n",
            sum(v_ir)/1e6, sum(v_rf)/1e6,
            100 * sum(v_ir) / max(1e-9, sum(v_ir + v_rf))))

write.csv(res_df, out_csv, row.names = FALSE)
cat("DONE! Saved:", out_csv, "\n")
