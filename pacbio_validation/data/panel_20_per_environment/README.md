# PacBio quota panel

The source panel contains up to 20 BioSamples per environment and panel group. Canonical Soil has 4, challenging Freshwater has 5, challenging Wastewater has 19, and canonical Freshwater has no confirmed sample.

The `panel` column records sampling strata. `../../external_test/evaluation_groups.tsv` records the specimen-based evaluation groups: three influent samples are canonical, three activated-sludge samples are challenging, and 17 other source-panel Wastewater samples have predictions but are excluded from the formal evaluation.

The 20 challenging Marine samples are direct Fram Strait seawater. The screening rule classified polar/Fram Strait geography as challenging within the Marine label; this is a geographic transfer test, not a different specimen type. The external evaluation retains that prespecified Marine grouping.

The five challenging Freshwater samples are direct wetland water from `PRJNA1425911`. Their source title explicitly identifies anthropogenic pollution, which supports the challenging assignment independently of the screening rule's generic `wetland` keyword. There is no verified canonical Freshwater sample in this selection.

Selection is deterministic with fixed non-date seed `42`. Within each panel/environment, the algorithm samples across different BioProjects before taking a second BioSample from a project; ties are ranked by SHA-256 of the seed and accession IDs. No outcome or model score is used.

`selected_biosamples.tsv` contains the chosen BioSamples and FASTA paths. `summary.tsv` reports available and chosen counts; `allocation.tsv` records the disposition of all 305 register rows; `selection_config.json` freezes the seed, quotas, algorithm and source hashes. Rebuild with `python3 pacbio_validation/scripts/build_quota_panel.py`.
