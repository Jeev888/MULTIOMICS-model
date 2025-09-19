# Multi-Omics Integration for TCGA-LUAD Patient Subtyping

This repository contains a Jupyter Notebook (`Multiomics_model.ipynb`) that implements an end-to-end pipeline for identifying molecular subtypes in Lung Adenocarcinoma (LUAD) patients. The approach leverages a multi-view deep learning model to integrate four different types of omics data from The Cancer Genome Atlas (TCGA).

## Workflow Overview

The pipeline is structured into several distinct stages within the notebook:
1.  **Data Acquisition:** Programmatically downloads overlapping multi-omics data and associated clinical metadata for the TCGA-LUAD cohort from the GDC API.
2.  **Omics-Specific Preprocessing:** Each of the four data types (Proteomics, RNA-Seq, Somatic Mutations, Copy Number Variation) undergoes a tailored preprocessing and feature engineering workflow to create a standardized, machine-learning-ready feature matrix.
3.  **Feature Selection:** High-dimensional data, particularly RNA-Seq, is subjected to an advanced feature selection process to reduce noise and computational complexity.
4.  **Multi-View Model Integration:** A custom multi-view Variational Autoencoder (VAE) with a Multi-Head Attention mechanism is trained to integrate the four distinct omics views into a single, comprehensive latent embedding for each patient.
5.  **Clustering & Subtype Analysis:** Agglomerative Hierarchical Clustering is performed on the integrated embeddings to identify patient subtypes. The optimal number of clusters is determined using multiple validation metrics, and the resulting subtypes are analyzed for key distinguishing features.

The key analytical outcomes of this pipeline are summarized in the **Key Results** section below.

---

## Key Results

The execution of the notebook yields the following key results:

### Data Cohort
-   A cohort of **356 overlapping samples** from the TCGA-LUAD project was successfully identified and downloaded. These samples have complete data across all four omics types (RNA-Seq, Somatic Mutations, Proteomics, and CNV).

### Feature Engineering & Selection Summary
-   **Proteomics:** The data was unified into a **356 x 468** matrix (samples x peptides). 19 peptides with no expression across all samples were removed, and 4,215 missing values were imputed using an MLP-based Iterative Imputer.
-   **RNA-Seq:** The high-dimensional gene expression data (originally ~59,000 genes) was successfully reduced to **5,000 features** using a custom autoencoder-based feature selection model.
-   **Copy Number Variation (CNV):** Segment-level data was engineered into a fixed-size feature matrix of **364 features** per sample, capturing chromosomal statistics, LUAD-specific regional changes, and global genomic instability metrics.
-   **Somatic Mutations:** Sparse MAF files were converted into a dense feature matrix with **8,270 features**, including mutation counts, types, impacts, and binary indicators for mutations in key LUAD driver genes and pathways.

### Model Integration & Clustering Outcome
-   The multi-view VAE model successfully converged after 150 epochs, integrating the four distinct omics views into a unified **128-dimensional latent embedding** for each of the 356 patients.
-   Hierarchical clustering performed on these embeddings identified an optimal number of **8 patient subtypes**.
-   The identified clusters showed a varied distribution in size, ranging from **16 to 66 patients** per cluster, suggesting distinct and non-uniform subgroupings within the cohort.
-   UMAP visualization confirmed clear separation between the 8 identified clusters in the reduced-dimensional space.

### Key Distinguishing Features (Feature Importance)
A Random Forest classifier identified the most important features from each omic view that distinguished the 8 subtypes:
-   **CNV:** The most influential features were related to the mean segment values and amplification/deletion proportions on specific chromosomes, particularly **Chromosome 2, 8, and 16**.
-   **Mutations:** The top distinguishing features were the mutation statuses of specific genes, with the features at indices **491-499** having the highest importance scores.
-   **RNA-Seq:** Gene expression levels were critical differentiators, with the features at indices **307, 89, and 476** being among the most important.
-   **Proteomics:** The expression levels of specific peptides, such as those at indices **276, 277, and 116**, were identified as key drivers of the clustering.

### Final Output
-   The primary output of the pipeline is **`integration_results.csv`**, a file containing the final cluster assignment (from 1 to 8) and the corresponding 128-dimensional latent embedding for each of the 356 patient samples. This file serves as the basis for downstream survival analysis and biological interpretation of the subtypes.

---

## 1. Data Acquisition (Cell 1)

This section uses the `TCGASampleOverlapCounter` class to communicate with the GDC API and download the necessary data.

-   **Data Source:** The Cancer Genome Atlas (TCGA) via the GDC API (`https://api.gdc.cancer.gov/`).
-   **Project:** TCGA-LUAD (Lung Adenocarcinoma).
-   **Methodology:**
    1.  The script queries for case IDs that have data available for all four specified omics types.
    2.  It identifies a cohort of **356 overlapping samples** that have a complete multi-omics profile.
    3.  It downloads the raw data files for these samples.
    4.  It fetches extensive clinical, demographic, and exposure metadata for each case.
-   **Omics Data Types Downloaded:**
    -   **RNA-Seq:** Gene Expression Quantification (`.tsv`)
    -   **Somatic Mutations:** Masked Somatic Mutation (`.maf.gz`)
    -   **Proteomics:** Protein Expression Quantification (`.tsv`)
    -   **Copy Number Variation (CNV):** Copy Number Segment (`.txt`)
-   **Outputs:**
    -   Raw data files stored in `./data/tcga_files/` under subdirectories for each omics type.
    -   A mapping file: `TCGA-LUAD_sample_mapping.csv`.
    -   Clinical metadata files for each omics type (e.g., `TCGA-LUAD_rna_seq_clinical_metadata.csv`).

## 2. Omics-Specific Preprocessing & Feature Engineering

Each data type requires a unique approach to transform it from raw data into a numerical feature matrix.

### Proteomics (Cell 2)
-   **Goal:** Create a unified sample-by-peptide expression matrix.
-   **Steps:**
    1.  **Unification:** All unique peptide targets across the 356 samples are identified (487 total).
    2.  **Matrix Creation:** A matrix of (356 samples) x (487 peptides) is created.
    3.  **Imputation:** Peptides missing across all samples are removed. The remaining missing values are imputed using `sklearn.impute.IterativeImputer` with an `MLPRegressor`, which models each feature as a function of others.
    4.  **Standardization:** The final matrix is standardized using `StandardScaler`.
-   **Output:** `unified_dataset.csv`

### RNA-Seq (Cell 3 & 4)
-   **Goal:** Create a standardized gene expression matrix and select the most relevant features.
-   **Steps (Preprocessing - Cell 3):**
    1.  **Unification:** A list of all unique gene targets is compiled (~59,000 genes).
    2.  **Matrix Creation:** A (356 samples) x (~59,000 genes) matrix is created using `tpm_unstranded` values.
    3.  **Filtering & Imputation:** Genes with zero expression across all samples are removed. Any remaining missing values are imputed using `KNNImputer`.
    4.  **Standardization:** The data is standardized using `StandardScaler`.
-   **Steps (Feature Selection - Cell 4):**
    1.  An **Enhanced Feature Selector** is used to reduce dimensionality from ~56,000 to 5,000 features.
    2.  An initial score is calculated for each gene based on a combination of variance, Truncated SVD, and mutual information.
    3.  A custom **autoencoder with a feature importance layer** is trained to learn a sparse representation, identifying the most critical genes for data reconstruction.
    4.  The final feature importance is a weighted average of the initial score and the autoencoder's learned importance.
-   **Output:** `selected_features_dataset.csv` (containing the 5,000 selected RNA-seq features).

### Somatic Mutations (Cell 6)
-   **Goal:** Convert sparse mutation data into a dense, informative feature matrix.
-   **Steps:**
    1.  **Filtering:** Raw MAF files are filtered to keep only high-quality mutations based on VAF (Variant Allele Frequency) and read depth.
    2.  **Feature Engineering:** A rich feature set is created for each sample, including:
        -   Counts of different mutation types (e.g., `Missense_Count`, `Nonsense_Count`).
        -   Counts of mutation impacts (`HIGH`, `MODERATE`).
        -   Overall mutation burden and mean VAF.
        -   Binary features for mutations in known LUAD driver genes and critical pathways.
    3.  **Imputation:** For samples with no mutation data, features are imputed based on the median values of the most similar samples (determined by pathway and driver gene mutation profiles).
-   **Output:** `unified_somatic_mutations.csv`

### Copy Number Variation (CNV) (Cell 5)
-   **Goal:** Engineer a fixed-length feature vector from variable-length segment files.
-   **Steps:**
    1.  **Feature Engineering:** For each sample, a comprehensive set of features (364 total) is engineered, including:
        -   **Chromosome-level stats:** Mean, median, and standard deviation of `Segment_Mean`.
        -   **CNV Proportions:** Fraction of each chromosome amplified or deleted.
        -   **LUAD-specific Regions:** Mean segment values for known LUAD-related chromosomal arms (e.g., `3q`, `5p`).
        -   **Global Features:** Genome-wide mutation burden, weighted means, and oscillation counts to measure genomic instability.
    2.  **Cleaning & Standardization:** The resulting matrix is cleaned, imputed with `KNNImputer`, and standardized.
-   **Output:** `unified_cnv_dataset.csv`

## 3. Multi-View Integration Model (Cell 8)

This is the core of the project, where the four preprocessed omics views are integrated.

-   **Architecture:** A **Multi-View Variational Autoencoder (VAE)**.
    -   **Encoders:** Each of the four views is passed through its own dedicated VAE (`ViewEncoder`), which learns a 128-dimensional latent representation for that specific data type.
    -   **Fusion:** The latent representations from all four encoders are then fused using a **Multi-Head Attention** layer. This allows the model to dynamically weigh the contribution of each omics type for each sample.
    -   **Integrated Embedding:** The output of the attention layer is processed by a final fusion network to produce a single, unified 128-dimensional embedding that captures the integrated multi-omics state of each patient.
-   **Training:**
    -   The model is trained end-to-end to minimize a combined loss function consisting of:
        1.  **Reconstruction Loss:** Ensures that the individual and fused representations retain sufficient information to reconstruct the original views.
        2.  **KL Divergence Loss:** A regularization term that encourages a smooth and meaningful latent space.

## 4. Clustering and Subtype Analysis (Cell 8)

The final integrated embeddings are used to discover patient subtypes.

-   **Clustering Method:** Agglomerative Hierarchical Clustering with 'ward' linkage.
-   **Optimal Cluster Determination:** The optimal number of clusters (`k`) is determined by evaluating a range from 2 to 10. The final `k=8` was chosen based on a combination of three metrics:
    1.  **Cluster Stability (Bootstrap):** Measures the robustness of clusters to data resampling.
    2.  **Davies-Bouldin Score:** A metric of cluster separation versus compactness.
    3.  **Relative Validity Index:** A custom metric comparing between-cluster separation to within-cluster compactness.
-   **Analysis & Visualization:**
    -   **Dendrogram:** Visualizes the hierarchical relationships between the identified clusters.
    -   **UMAP Plot:** A 2D visualization of the 128-dimensional embeddings, colored by cluster, showing the separation of the subtypes.
    -   **Feature Importance:** A Random Forest classifier is trained on the original omics data to identify the top features from each data type that distinguish the 8 clusters.

## How to Run

1.  Ensure all required libraries are installed (`pandas`, `scikit-learn`, `torch`, `umap-learn`, `lifelines`, etc.). The notebook includes pip install commands for key libraries.
2.  Execute the cells in the `Multiomics_model.ipynb` notebook sequentially. The process will take a significant amount of time, especially for data download and model training.
3.  The intermediate and final output files will be generated in the specified directories.

## Output Files

-   **Processed Data Views:**
    -   `case_id_processed_cnv_view.csv`
    -   `case_id_processed_mutations_view.csv`
    -   `case_id_processed_selected_features_view.csv`
    -   `case_id_proteomics_view.csv`
-   **Final Results:**
    -   `integration_results.csv`: Contains the final 128-dimensional embedding and assigned cluster for each of the 356 samples.
    -   `cluster_evaluation.png`: Plots showing the metrics used to determine the optimal number of clusters.
    -   `dendrogram.png`: Visualization of the hierarchical clustering.
    -   `cluster_umap.png`: 2D UMAP visualization of the final patient subtypes.
