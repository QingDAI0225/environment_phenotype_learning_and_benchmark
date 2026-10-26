# What the 305 downloaded PacBio metagenomes actually sample

Sample-level fields and BioSample attributes are in
[`download_sample_metadata.tsv`](download_sample_metadata.tsv); the project-level
aggregation is in [`download_project_metadata.tsv`](download_project_metadata.tsv).
Blank fields mean the archive did not supply the value. Depth values below are
reported as submitted; their unit is not inferred when missing.

The current panel rule makes **human gut = canonical** and **nonhuman gut =
challenging**, unless a keyword changes the assignment. It does not require
healthy controls in canonical. Other challenging triggers are habitat terms
such as Arctic, peat, biocrust, wetland, and digester. 

## Canonical gut — 54 BioSamples, 11 BioProjects

| BioProject | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJDB17221 | 3 | Human feces from **multiple-sclerosis patients**: project abstract says two relapsing-remitting and one secondary-progressive PacBio HiFi specimens. | Japan; exact phenotype mapping to the three BioSample IDs is not provided in the exported BioSample attributes. |
| PRJEB50473 | 1 | Feces of one healthy human donor, used for MAG reconstruction. | Donor/site details sparse. |
| PRJEB88618 | 1 | A human gut community used as a long-read assembler benchmark. | United Kingdom; individual donor condition not supplied. |
| PRJEB90666 | 4 | Stool from participants with **inflammatory bowel disease**, used to test storage and high-molecular-weight DNA extraction. | United Kingdom; sample descriptions explicitly say IBD. |
| PRJNA1052403 | 23 | Human feces in a T2D study: project says 8 healthy controls, 8 T2D, 7 T2D with cardiovascular disease. | Beijing, China. Per-BioSample case/control labels are absent in the exported attributes, so do not assign a disease class to an individual accession from this table. |
| PRJNA1207694 | 5 | Four named time points for `Infant 2` stool plus a fifth sample `HP_xy001` in a gut epigenetic-variation study. | New York City. The fifth sample's host/age is not established by its BioSample fields. |
| PRJNA1445377 | 1 | Human donor feces in a human/cattle/pig platform-comparison study. | South Korea. |
| PRJNA1512081 | 3 | Human fecal microbiome, alongside metatranscriptomic and other multiomics data. | Seoul, South Korea; clinical status not supplied. |
| PRJNA754443 | 11 | Human stool from a **live-biotherapeutic clinical trial** comparing sequencing methods. | California, USA; treatment/time-point details occur in run aliases and paper, not as a standardized disease column in these BioSamples. |
| PRJNA798244 | 1 | Feces of a healthy Korean adult omnivore, used for HiFi MAG assembly. | Seoul, South Korea. |
| PRJNA893826 | 1 | Human feces in culture-independent diagnostic/genomic-surveillance work. | Queensland, Australia; patient status is not specified in the BioSample fields. |

## Canonical marine — 69 BioSamples, 18 BioProjects

| BioProject(s) | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJDB11069 | 4 | Pelagic Pacific seawater microbial communities from 5, 90, 200 and 300 m; metaepigenomic study. | Pacific Ocean. |
| PRJEB107967 | 4 | Tara Pacific expedition marine nano/microplankton fractions with metagenomes and metatranscriptomes. | Ocean expedition sample IDs; per-row location is sparse in the local archive. |
| PRJEB52999 | 29 | Sequentially filtered **surface seawater** during the 2020 spring phytoplankton bloom. | Helgoland, North Sea; repeated time-series samples from one study. |
| PRJEB66156 | 1 | Surface seawater near Herschel Island. | Canadian Arctic; **polar setting was missed by the keyword panel assignment** and is more naturally challenging marine. |
| PRJEB71397 | 2 | South Pacific Gyre seawater, stations 06 and 08, 20 m, filtered at 0.8 µm. | Central South Pacific. |
| PRJNA1088973 | 4 | Mediterranean water-column depth/season profile, 15–75 m, PacBio CCS. | Off Alicante, Spain. |
| PRJNA1201851 | 7 | Nearshore/offshore surface seawater in a diel multiomics sampling series, with chemistry fields such as salinity and temperature. | Kāneʻohe Bay, Hawaiʻi; these are repeated time/site samples. |
| PRJNA1220790, PRJNA1220791, PRJNA1220797, PRJNA1220803, PRJNA1220805, PRJNA1220921, PRJNA1220941, PRJNA1220977 | 8 | Untreated coastal surface seawater, one BioSample in each JGI BioProject. | Southern California Bight, USA; **eight accessions from one related sampling series**, not eight independent studies. |
| PRJNA1263017 | 1 | One litre of **surface seawater collected near a suspended copper panel** in a marine-biofilm study. | Key West, USA; nearby copper treatment makes “ordinary marine control” questionable. |
| PRJNA1275043 | 1 | Oceanic water from Station ALOHA in the North Pacific Subtropical Gyre. | North Pacific Ocean. |
| PRJNA853328 | 8 | Marine water-column communities sampled at roughly 5–45 m for a long-versus-short-read comparison. | California coast, USA. |

## Canonical soil — 4 BioSamples, 3 BioProjects

| BioProject | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJEB108436 | 2 | Separate organic and mineral forest-soil layers. | Sweden, coniferous forest; submitted depth values `50-150` and `150-250` have no unit in the exported field. |
| PRJEB88618 | 1 | Soil community in a multi-biome assembler benchmark. | United Kingdom; detailed site/material metadata sparse. |
| PRJEB97182 | 1 | Cultivated soil between two lettuce rows in a tunnel-farming setup. | France; a cropland specimen, not untouched natural soil. |

## Canonical wastewater — 24 BioSamples, 17 BioProjects

| BioProject(s) | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJNA1029199, PRJNA1029200, PRJNA1029205, PRJNA1029208, PRJNA1029209, PRJNA1029211, PRJNA1029214–PRJNA1029219, PRJNA1029220, PRJNA1029222, PRJNA1029224 | 15 | Activated sludge or sludge from **pilot-scale biological nutrient-removal reactors** at a wastewater-treatment plant. | Madison/Nine Springs, Wisconsin, USA; 15 JGI BioProjects from a related facility series. |
| PRJNA1156690 | 4 | Biological nutrient-removal wastewater communities in a reduced-dissolved-oxygen study. | Virginia, USA; treatment conditions are study-level, not explicit per-sample attributes. |
| PRJNA1333415 | 5 | Aerated sludge from a pilot nutrient-removal plant, with different study days/oxygen-operation conditions. | Pomona, California, USA; not a generic untreated influent sample. |

## Challenging freshwater — 5 BioSamples, 1 BioProject

| BioProject | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJNA1425911 | 5 | Surface water from five **anthropogenically impacted wetland sites** (`SP1`–`SP5`). | Tshirela/Sharpeville, South Africa, September 2024. |

## Challenging gut — 51 BioSamples, 17 BioProjects

| BioProject(s) | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJDB39835 | 10 | Feces from specific-pathogen-free mice in a high-frequency time-series study. | Kanagawa, Japan; several records are repeated observations of mice, not distinct host species. |
| PRJEB60080 | 3 | Pig feces with dietary treatments `A1` sunflower oil 5% or `A2` sunflower oil plus FB1. | Toulouse, France. |
| PRJEB65885 | 1 | Mouse fecal material used to compare short-read, HiFi and hybrid assembly. | Detailed location sparse. |
| PRJEB73981 | 8 | **Pools of colon contents** from male laboratory mice, stratified by ages 2–30 months. | Germany; each BioSample combines 2–5 mice, so eight BioSamples are not eight independent animals. |
| PRJNA1073587 | 2 | Giant-panda gut metagenomes (`HiFi_DD`, `HiFi_DG`). | Chengdu, China; exact stool versus intestinal-content material is not given in the BioSample fields. |
| PRJNA1314805 | 2 | Mouse fecal DNA collected in an International Space Station study. | Spaceflight condition; original fecal-community reads are linked to the MAG publication. |
| PRJNA1340093, PRJNA1340468, PRJNA1340529, PRJNA1343562, PRJNA1343929, PRJNA1343987 | 6 | Mealworm-larva gut microbial communities, one BioSample per JGI BioProject. | Newark, Delaware, USA; six related projects. |
| PRJNA1425444 | 6 | Field-cricket **hindgut** communities used for bacterial MAG refinement. | Tokyo, Japan. |
| PRJNA1445377 | 2 | One cattle-feces and one pig-feces specimen from a platform-comparison study. | South Korea. |
| PRJNA1480958 | 6 | Human gut specimens **before and after FMT** from an ulcerative-colitis cohort (`pre-FMT1`–`post-FMT3`). | Yunnan, China. The BioSample host is misspelled `Homo. Sapiens`; the keyword rule incorrectly calls this “nonhuman”, although the intervention makes it challenging on biological grounds. |
| PRJNA595610 | 1 | Feces from a parasite-infected wether (castrated sheep). | USA. |
| PRJNA748109 | 4 | Chicken intestinal communities from duodenum, jejunum, ileum and colorectum. | Shenzhen, China; a separate cecum run was not admitted to the strict register. |

## Challenging marine — 55 BioSamples, 4 BioProjects

| BioProject | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJEB41592 | 3 | Filtered water-column seawater at 12, 15 and 50 m. | Arctic Fram Strait, 2018 cruise. |
| PRJEB52171 | 8 | Remote-access-sampler seawater across seasons, about 80–109 m. | Western Fram Strait; HgCl₂ preserved before filtration. |
| PRJEB58071 | 1 | 0.2–3 µm seawater fraction at 35 m. | Eastern Fram Strait, September 2020 cruise. |
| PRJEB67368 | 43 | Repeated remote-access-sampler seawater samples across seasons/years, variable shallow water-column depths. | Eastern Fram Strait; 43 BioSamples from one long time series, one more candidate lacked a public ENA FASTQ and is unresolved. |

## Challenging soil — 24 BioSamples, 20 BioProjects

| BioProject(s) | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJEB108436 | 4 | Forest-floor **litter** and pools of litter, organic, mineral or all layers. | Sweden, same study as its two canonical soil specimens; pooled layers are composite samples. |
| PRJNA1126331 | 2 | Soil from Antarctic geothermal habitats. | Antarctica, submitted depth `10cm`. |
| PRJNA1148538, PRJNA1148567, PRJNA1148568, PRJNA1148570, PRJNA1148584, PRJNA1148591, PRJNA1148637 | 7 | Permafrost peat from Stordalen Mire, with sample names indicating `1-5` or `20-24` intervals and P/S/E microhabitats. | Northern Sweden; seven one-sample JGI BioProjects from one mire study. Interval units are not repeated in the exported field. |
| PRJNA1324587, PRJNA1324596, PRJNA1324599, PRJNA1324603, PRJNA1324654, PRJNA1324702, PRJNA1324703, PRJNA1324922, PRJNA1324923, PRJNA1325016 | 10 | **Desert biological soil crust** communities. | Utah, Arizona and New Mexico, USA; ten related one-sample JGI BioProjects. |
| PRJNA1456484 | 1 | Arctic tundra active-layer surface soil. | Cambridge Bay, Canada; NCBI instrument label conflicts with study Revio method, but original file/header establish HiFi. |

## Challenging wastewater — 19 BioSamples, 11 BioProjects

| BioProject(s) | n | Actual source and condition | Location / metadata limit |
|---|---:|---|---|
| PRJEB48021 | 1 | Biomass from a **full-scale mesophilic anaerobic digester at Fredericia WWTP**. | Denmark. |
| PRJEB83306 | 9 | Three **influent**, three **effluent**, and three **dried-sludge** WWTP specimens (`INF1–3`, `EFF1–3`, `SLU1–3`). | Finland. These are ordinary treatment-stream materials; the challenge keyword was triggered by the *sulfonamide-resistance study title*, not by an anaerobic/industrial specimen. Reassignment needs an explicit panel rule. |
| PRJNA1029226, PRJNA1029228, PRJNA1029229, PRJNA1029230, PRJNA1029233, PRJNA1339901, PRJNA1340259 | 7 | Biomass from **acid-phase anaerobic digesters** receiving primary and waste-activated sludge. | Madison WWTP, Wisconsin, USA; seven related JGI BioProjects. |
| PRJNA768576, PRJNA768577 | 2 | Acid-phase WWTP digester sludge. | Madison, Wisconsin, USA; same facility family as above. |

## Metadata and panel issues to resolve before using labels

1. `canonical` gut includes patients with MS, IBD and T2D as well as treated clinical-trial stool. It means human-origin under the present rule, **not healthy reference gut**. `PRJNA1052403` has an aggregate 8/8/7 phenotype breakdown, but the local per-BioSample attributes do not supply the group assignment.
2. `PRJEB66156` is Arctic seawater but sits in canonical marine because the keyword classifier missed the polar geography. `PRJNA1263017` is seawater near a copper-treated panel, so its ordinary-marine status also needs judgment.
3. `PRJEB83306` sits in challenging wastewater because `sul4`/sulfonamide in the study title matched the broad `sulf*` keyword. Its actual samples are influent, effluent and dried sludge. This is a **classification artifact**, not evidence that all nine are anaerobic-digester samples.
4. `PRJNA1480958` has a typographical host value `Homo. Sapiens`; the classifier's `nonhuman_host` reason is wrong. Its FMT before/after intervention still makes it a legitimate challenging candidate if intervention is a chosen challenge criterion.
5. Multiple BioProjects in the Madison WWTP, Southern California seawater, Stordalen peat, desert biocrust and mealworm series are not independent studies. One BioSample can also pool several original specimens (`PRJEB73981`, `PRJEB108436`).

The FASTQ download target set remains the same while these **panel labels** are
reviewed; no newly unresolved or excluded accession was added to the download.
