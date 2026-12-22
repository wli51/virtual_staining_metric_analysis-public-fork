#!/usr/bin/env python
# coding: utf-8

# # Joint CP and MorphEm UMAPs
# Sample up to 500 nuclei per cell line as in 4.1, visiting distinct wells before repeating any.
# Match by FOV and nucleus ID across all sources, including the undegraded reference.

# In[1]:


import sys
from pathlib import Path

from IPython.display import Image, display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.profile_umap import export_umaps, joint_umaps

results = project / '4.degradation_analysis/results/4.0.profile_umap'


# ## Pool sources before fitting PCA and UMAP
# Concatenate reference-scaled, correlation-pruned CP groups and use joint MorphEm channels without rescaling.
# Fit each backend separately with the profiling recipe.
# Reuse cached coordinates when the sample, processed inputs and recipe match, or pass `refresh=True` to refit.

# In[2]:


embeddings = joint_umaps(results, per_line=500, seed=42)


# ## Cell line, seeding density and Gaussian blur
# Read across each row to compare annotations on the same points.
# The rows share column legends but have independent coordinates.
# Export the comparison, each row, individual panels and supplement as 400 dpi PNGs and PDFs with rasterized points.

# In[3]:


export_umaps(embeddings, project, results)
display(Image(filename=str(results / 'umap_joint.png'), width=1500))


# ## Supplementary figure: platemap
# Recolor the same points by the assay layout associated with each plate barcode.

# In[4]:


display(Image(filename=str(results / 'umap_platemap.png'), width=550))
