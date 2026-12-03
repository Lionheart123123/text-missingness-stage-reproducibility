# When Does Text Go Missing?
Core replication release v1.0.1 for the paired encoding-stage experiments on CMU-MOSI and CMU-MOSEI, by Zhipeng Xu.

## Reproduce the published displays
With Python 3.11 or later, run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python figure1_protocol.py --output figures
python figures.py --output figures
```

The first script renders the 14-row paired comparison from aggregate estimates and verifies the display against the reference LaTeX table. The plotting scripts draw the experimental design and Figures 2–5. The statistical functions in reproduce.py and sensitivity.py describe the clip pairing, within-clip averaging and source-video bootstrap used with local predictions. Regenerating estimates from observations requires separately obtained inputs. The aggregate workflow does not refit models.

## Experimental materials
masking.py contains the aligned-50 span sampler. text_mlp.py contains the independent baseline network and requires PyTorch to import (study version 2.7.1). The training directory preserves experiment configurations and protocol notes for the seven model–dataset combinations. File references in the historical protocols describe the original experiment environment. The public package contains no upstream model implementations. See the [LMF implementation](https://github.com/Justin1904/Low-rank-Multimodal-Fusion) and [pinned LNLN implementation](https://github.com/Haoyu-ha/LNLN/tree/80a052c62b7b3b7a6cb6956846e9d9c121f56eda) for their respective sources.

## Data access
Obtain the aligned-50 files through the [MMSA distribution](https://github.com/thuiar/MMSA#dataset) under the providers' terms. The MOSI and MOSEI configuration files record the dataset SHA-256 digests and frozen BERT revision. The summaries directory contains counts, aggregate metrics and run-level summaries. Source data, prediction and donor records, identifiers, checkpoints, optimizer state and caches are excluded.

## License
MIT applies to the author's original software. Dataset providers and upstream projects retain their respective rights and terms.
