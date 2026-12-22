#!/usr/bin/env python
# coding: utf-8

# # Do image quality metrics track CP and MorphEm distortion at fixed blur?
# Match production IQA and profiles by source fingerprint, FOV and nucleus ID using the full cohort retained across all ten CP groups, not the sample in 4.1.
# Reverse SSIM, PSNR, their foreground versions and spectral PCC; keep MAE, LPIPS and DISTS in their original direction.
# Positive correlations mean higher loss accompanies greater profile distortion.

# In[1]:


import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.joint import (
    binned_corr, correlation_maps, correlation_summary, joint_cp, joint_morphem,
    plot_summaries, scatter_cp,
)

results = project / '4.degradation_analysis/results/4.2.metric_distortion'
bins = 10
labels = {'spearman': 'Spearman rho', 'quantile': f'{100 / bins:g}% binned r'}
fields = {}
scores = {method: {} for method in labels}
for backend, analyze in [('CP', joint_cp), ('MorphEm', joint_morphem)]:
    (results / backend.lower()).mkdir(parents=True, exist_ok=True)
    data, rho, support, bin_r = analyze(bins=bins)
    fields[backend] = data
    scores['spearman'][backend] = rho
    scores['quantile'][backend] = bin_r
    print(f'{backend}: {len(data):,} source–FOV pairs · {rho.shape[1]} groups')
    display(support.groupby(level='metric_name').min().min(axis=1).rename('Minimum paired nuclei per correlation'))


# ## Whole-profile tracking across FOVs
# Average paired nucleus cosine distances within each field using concatenated reference-standardized CP features or all 1,920 native MorphEm dimensions.
# Larger CP groups contribute more dimensions.
# Average metric losses equally across channels, then across complete nuclei per FOV, scaling each metric to its observed range pooled across blur levels.
# Each point represents one metric and FOV; lines show ordinary least-squares fits and labels show Spearman ρ in legend order.
# Solid and dashed KDE contours enclose approximately 50% and 90% of each fitted density.
# 
# At each blur level, compare Spearman ρ with Pearson r on quantile-bin numbers across the same FOVs.
# Rank loss and distortion separately, assigning ties their average rank, and divide each rank scale into ten equal percentile intervals.

# In[2]:


for backend, data in fields.items():
    print(backend)
    fov_stats = {}
    for source, group in data.groupby(level='source', sort=False):
        fov_stats[source] = pd.DataFrame({
            'Spearman ρ': group.corr(method='spearman')['distance'],
            labels['quantile']: binned_corr(group, bins)['distance'],
        }).drop('distance')
    display(pd.concat(fov_stats, axis=1).round(3))
    for name, options in [('scatter_fit', {}), ('scatter_points', {'fits': False}), ('kde', {'kde': True})]:
        fig = scatter_cp(data, profile=backend, seed=42, **options)
        fig.savefig(results / backend.lower() / f'{name}.png', dpi=200)
        plt.show()


# ## Within-line correlations across nuclei
# At each blur level and cell line, correlate channel loss with the corresponding profile distance using finite pairs.
# Constant inputs and fewer than three pairs yield undefined correlations.
# Nuclei share wells and FOVs, so associations are descriptive.
# 
# Take the median across cell lines, then the median across ten whole CP compartment–channel groups or five MorphEm channels.
# The two side-by-side comparisons show Spearman ρ and quantile-binned r, each with shared metric order, blur order and color limits.

# In[3]:


for method, tables in scores.items():
    label = labels[method].replace('rho', 'ρ')
    summaries = {}
    for backend, table in tables.items():
        summaries[backend] = correlation_summary(table, fields[backend])
        fig = plot_summaries({backend: summaries[backend]}, label)
        fig.savefig(results / backend.lower() / f'{method}_summary.png', dpi=200)
        plt.show()
    fig = plot_summaries(summaries, label)
    fig.savefig(results / f'{method}_stitched.png', dpi=200)
    plt.show()


# ## Metric-specific heatmaps
# Export all metrics and select one below to compare both methods and backends.
# CP shows compartment–channel groups and their feature families; MorphEm shows channels.
# The first maps rank rows by decreasing mean distortion with fixed cell-line order within blur blocks.
# The remaining maps cluster both axes by Euclidean distance and complete linkage.
# Blue indicates negative association, red positive, white zero and grey undefined.

# In[4]:


maps = {}
for method, tables in scores.items():
    for backend, table in tables.items():
        maps[method, backend] = correlation_maps(
            table, project, legend=labels[method], output_dir=results / backend.lower() / method
        )
print(', '.join(fields['CP'].columns.drop('distance')))


# In[5]:


metric = 'ssim'
for (method, backend), images in maps.items():
    print(f'{backend} · {metric.upper()} · {labels[method]}')
    for png in images[metric]:
        display(Image(data=png, width=1500))
