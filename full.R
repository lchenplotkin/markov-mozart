library(march)

# Prime list (not used here, remove if unnecessary)
primes_list <- list(2, 3, 5, 7, 11, 13)

# List of directories to process
dir_list <- list(
  'sonata_txts/beethoven',
  'sonata_txts/mozart',
  'sonata_txts/haydn',
  'sonata_txts/schubert',
  'quartet_txts/beethoven',
  'quartet_txts/mozart',
  'quartet_txts/haydn'
)

for (datadir in dir_list) {
  
  files <- list.files(path = datadir, pattern = "\\.txt$", full.names = TRUE)
  
  results <- data.frame(
    filename = character(),
    phi1 = I(list()),
    phi2 = I(list()),
    phi3 = I(list()),
    bic_mtd1 = numeric(),
    bic_mtd2 = numeric(),
    bic_mtd3 = numeric(),
    sample_length = numeric(),
    stringsAsFactors = FALSE
  )
  
  for (file in files) {
    cat("Processing:", basename(file), "\n")
    
    raw_line <- tryCatch(readLines(file), error = function(e) character(0))
    if (length(raw_line) == 0) {
      cat("Skipping empty or unreadable file:", file, "\n")
      next
    }

    clean_line <- gsub("\\[|\\]", "", raw_line)
    temp_file <- tempfile(fileext = ".txt")
    writeLines(clean_line, temp_file)
    
    dataset <- tryCatch(
      march.dataset.loadFromFile(temp_file, MARGIN = 1, sep = ","),
      error = function(e) {
        cat("Error loading dataset from:", file, "\n")
        return(NULL)
      }
    )
    if (is.null(dataset)) next
    
    # Get sample length
    sample_length <- tryCatch({
      if (!is.null(dataset) && !is.null(dataset@ts)) {
        nrow(dataset@ts)
      } else {
        NA
      }
    }, error = function(e) NA)
    
    # Model construction with safety
    MC1  <- tryCatch(march.mc.construct(dataset, order = 1, maxOrder = 3), error = function(e) NULL)
    MC2  <- tryCatch(march.mc.construct(dataset, order = 2, maxOrder = 3), error = function(e) NULL)
    MTD1 <- tryCatch(march.mtd.construct(dataset, order = 1, maxOrder = 3), error = function(e) NULL)
    MTD2 <- tryCatch(march.mtd.construct(dataset, order = 2, maxOrder = 2), error = function(e) NULL)
    MTD3 <- tryCatch(march.mtd.construct(dataset, order = 3, maxOrder = 3), error = function(e) NULL)

    phi1 <- if (!is.null(MTD1)) MTD1@phi else NA
    phi2 <- if (!is.null(MTD2)) MTD2@phi else NA
    phi3 <- if (!is.null(MTD3)) MTD3@phi else NA
    
    # Get BICs for MTD1, MTD2 and MTD3
    bic_mtd1 <- if (!is.null(MTD1)) {
      tryCatch({
        bic_obj <- march.BIC(MTD1)
        as.numeric(bic_obj)  # Convert BIC object to numeric value
      }, error = function(e) NA)
    } else NA
    
    bic_mtd2 <- if (!is.null(MTD2)) {
      tryCatch({
        bic_obj <- march.BIC(MTD2)
        as.numeric(bic_obj)  # Convert BIC object to numeric value
      }, error = function(e) NA)
    } else NA
    
    bic_mtd3 <- if (!is.null(MTD3)) {
      tryCatch({
        bic_obj <- march.BIC(MTD3)
        as.numeric(bic_obj)  # Convert BIC object to numeric value
      }, error = function(e) NA)
    } else NA
    
    results <- rbind(
      results,
      data.frame(
        filename = basename(file),
        phi1 = I(list(phi1)),
        phi2 = I(list(phi2)),
        phi3 = I(list(phi3)),
        bic_mtd1 = bic_mtd1,
        bic_mtd2 = bic_mtd2,
        bic_mtd3 = bic_mtd3,
        sample_length = sample_length,
        stringsAsFactors = FALSE
      )
    )
    
    # Optional print output
    if (!is.null(phi1)) print(phi1)
    if (!is.null(phi2)) print(phi2)
    if (!is.null(phi3)) print(phi3)

    if (!is.null(MC1))  print(march.BIC(MC1))
    if (!is.null(MC2))  print(march.BIC(MC2))
    if (!is.null(MTD1)) print(march.BIC(MTD1))
    if (!is.null(MTD2)) print(march.BIC(MTD2))
    if (!is.null(MTD3)) print(march.BIC(MTD3))
  }

  # CSV-safe output
  results_csv <- data.frame(
    filename = results$filename,
    phi1 = sapply(results$phi1, function(x) if (all(is.na(x))) "NA" else paste(round(x, 4), collapse = ";")),
    phi2 = sapply(results$phi2, function(x) if (all(is.na(x))) "NA" else paste(round(x, 4), collapse = ";")),
    phi3 = sapply(results$phi3, function(x) if (all(is.na(x))) "NA" else paste(round(x, 4), collapse = ";")),
    bic_mtd1 = results$bic_mtd1,
    bic_mtd2 = results$bic_mtd2,
    bic_mtd3 = results$bic_mtd3,
    sample_length = results$sample_length
  )
  
  out_file <- paste0(gsub("/", "_", datadir), ".csv")
  write.csv(results_csv, out_file, row.names = FALSE)

  cat("Done! Output saved to", out_file, "\n")
}