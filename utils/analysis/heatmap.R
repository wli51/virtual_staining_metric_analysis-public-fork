suppressPackageStartupMessages({
    library(ComplexHeatmap)
    library(circlize)
})

read_table <- function(name) read.delim(paste0(name, '.tsv'), check.names = FALSE)
cells <- read_table('cells')
groups <- read_table('groups')
metrics <- commandArgs(trailingOnly = TRUE)
joint <- length(metrics) > 0
features <- read_table('features')

palette_for <- function(x, palette) {
    keys <- unique(x)
    setNames(hcl.colors(length(keys), palette), keys)
}
cells$source <- factor(cells$source, levels = unique(cells$source))
sample_colors <- list(source = setNames(hcl.colors(nlevels(cells$source), 'YlOrRd', rev = TRUE),
                                        levels(cells$source)),
                      cell_line = palette_for(cells$cell_line, 'Dynamic'))
palettes <- c(compartment = 'Dark 2', channel = 'Set 2', family = 'Dark 3')
tracks <- intersect(names(palettes), names(features))
feature_colors <- Map(palette_for, features[tracks], palettes[tracks])

if (joint) {
    bulk_cells <- cells
} else {
    cosine <- t(as.matrix(read_table('cosine')))
    delta <- t(as.matrix(read_table('delta')))
    bulk <- aggregate(t(cosine), cells[names(sample_colors)], mean, na.rm = TRUE)
    bulk_cells <- bulk[names(sample_colors)]
    bulk_cosine <- t(as.matrix(bulk[-c(1, 2)]))
}

plot_cp <- function(x, info, file, clustered = FALSE, blocked = FALSE) {
    fine <- 'feature' %in% names(info)
    samples <- if (fine) cells else bulk_cells
    # Rank and cluster on the original values; only the color scale saturates.
    if (joint || !identical(clustered, FALSE)) {
        rows <- seq_len(nrow(x))
        cols <- seq_len(ncol(x))
    } else {
        rows <- order(rowMeans(x, na.rm = TRUE), decreasing = TRUE)
        cols <- order(colMeans(x, na.rm = TRUE), decreasing = TRUE)
    }
    blocks <- NULL
    if (blocked || (!fine && !isTRUE(clustered))) {
        within_source <- if (fine || joint) samples$cell_line else -colMeans(x, na.rm = TRUE)
        cols <- order(samples$source, within_source)
        blocks <- samples$source[cols]
    }
    # Append only after both axes have been ordered by CP family distances.
    row_blocks <- NULL
    if (file == 'stitched') {
        morph <- aggregate(read_table('morphem'), cells[names(sample_colors)], mean, na.rm = TRUE)
        stopifnot(identical(morph[names(sample_colors)], bulk_cells))
        extra <- t(as.matrix(morph[-c(1, 2)]))
        rows <- c(rows, nrow(x) + order(rowMeans(extra, na.rm = TRUE), decreasing = TRUE))
        x <- rbind(x, extra)
        row_blocks <- factor(rep(c('CP', 'MorphEm'), c(nrow(info), nrow(extra))), levels = c('CP', 'MorphEm'))
        info <- rbind(info, data.frame(compartment = NA_character_, channel = rownames(extra), family = NA_character_))
    }
    tracks <- intersect(names(feature_colors), names(info))
    top <- HeatmapAnnotation(df = samples[cols, names(sample_colors)], col = sample_colors,
                             annotation_legend_param = list(cell_line = list(ncol = 2)))
    labels <- info[rows, tracks, drop = FALSE]
    left <- rowAnnotation(df = labels, col = feature_colors[tracks])
    if (joint) {
        colors <- colorRamp2(c(-1, 0, 1), c('#2166AC', '#FAFAFA', '#B2182B'))
        legend <- readLines('legend.txt', n = 1)
    } else {
        cap <- quantile(if (fine) delta else bulk_cosine, 0.99, na.rm = TRUE)
        colors <- colorRamp2(seq(0, cap, length.out = 9),
                             hcl.colors(9, if (fine) 'Inferno' else 'Viridis'))
        legend <- if (fine) 'Absolute change\n(reference SD)' else 'Cosine distance'
    }
    png(paste0(file, '.png'), width = 3200, height = if (fine) 2800 else 1500, res = 170)
    on.exit(dev.off())
    ht <- draw(Heatmap(x[rows, cols], name = legend,
                 col = colors, na_col = 'grey80', column_title = NULL,
                 top_annotation = top, left_annotation = left,
                 cluster_rows = clustered, row_dend_reorder = isTRUE(clustered),
                 cluster_columns = isTRUE(clustered),
                 row_split = row_blocks, cluster_row_slices = FALSE, row_gap = grid::unit(4, 'mm'),
                 column_split = blocks, cluster_column_slices = FALSE, column_gap = grid::unit(4, 'mm'),
                 column_labels = samples$cell_line[cols], column_names_gp = grid::gpar(fontsize = 7),
                 show_column_names = !fine, show_row_names = !fine,
                 row_labels = ifelse(is.na(labels[[1]]), labels$channel, do.call(paste, labels)),
                 row_names_gp = grid::gpar(fontsize = 8),
                 use_raster = fine, raster_quality = 3, raster_by_magick = FALSE))
    displayed <- cols[unlist(column_order(ht))]
    write.table(samples[displayed, ], paste0(file, '_columns.tsv'), sep = '\t', row.names = FALSE)
    write.table(info[rows[unlist(row_order(ht))], , drop = FALSE], paste0(file, '_rows.tsv'), sep = '\t', row.names = FALSE)
    if (isTRUE(clustered)) row_dend(ht)
}

if (joint) {
    whole <- groups$family == 'all'
    for (metric in metrics) {
        rho <- t(as.matrix(read_table(metric)))
        for (cluster in c(FALSE, TRUE)) {
            suffix <- if (cluster) '_clustered' else ''
            if (!'family' %in% names(groups)) {
                plot_cp(rho, groups, paste0(metric, '_whole', suffix), clustered = cluster)
                next
            }
            plot_cp(rho[whole, ], groups[whole, c('compartment', 'channel')],
                paste0(metric, '_whole', suffix), clustered = cluster)
            plot_cp(rho[!whole, ], groups[!whole, ],
                paste0(metric, '_family', suffix), clustered = cluster)
        }
    }
    quit(save = 'no')
}
plot_bulk <- function(x, info, name) {
    plot_cp(x, info, name)
    plot_cp(x, info, paste0(name, '_clustered'), clustered = TRUE)
}
if ('family' %in% names(groups)) {
    whole <- groups$family == 'all'
    plot_bulk(bulk_cosine[whole, ], groups[whole, c('compartment', 'channel')], 'whole')
    plot_bulk(bulk_cosine[!whole, ], groups[!whole, ], 'family')
    if (file.exists('morphem.tsv')) plot_cp(bulk_cosine[!whole, ], groups[!whole, ], 'stitched')
} else {
    plot_bulk(bulk_cosine, groups, 'whole')
}
plot_cp(delta, features, 'ranked')
tree <- plot_cp(delta, features, 'clustered', TRUE)
plot_cp(delta, features, 'ranked_grouped', blocked = TRUE)
plot_cp(delta, features, 'clustered_grouped', tree, TRUE)
