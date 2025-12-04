# MNIST Dimensionality Reduction: PCA vs SVD

This project supports my **IB Mathematics AA HL Extended Essay** on:

> **“Dimensionality Reduction using Matrix Decompositions: SVD and PCA.”**

The Python script `Analysis.py` compares **Principal Component Analysis (PCA)** and **Truncated Singular Value Decomposition (SVD)** on the **MNIST handwritten digit dataset**.  
The goal is to reduce the original **784-dimensional** images (28 x 28 pixels) into a smaller number of components while still retaining most of the important information.

---

##  1. What the Code Does

The script follows these main steps:

1. **Loads the MNIST dataset** (70,000 images of digits 0–9).
2. **Selects a random sample of 5,000 images** to make the program faster.
3. **Displays sample digits** (0–9) and saves them as an image file.
4. **Standardizes the data** so PCA/SVD work correctly.
5. Tests different numbers of components:
[7, 10, 20, 50, 100, 150, 200, 300, 400, 500]
6. For each number of components, the script:
- Runs **PCA** and computes **variance explained**  
- Runs **Truncated SVD** and computes **variance explained**  
- Splits the data into training/testing sets  
- Trains a **Logistic Regression** classifier  
- Measures **classification accuracy** for PCA and SVD  
7. Saves results into a **CSV file** and prints a summary table.
8. Generates **four comparison plots**:
- Variance explained vs components  
- Classification accuracy vs components  
- Dimensionality reduction percentage  
- “Efficiency” (accuracy per component)  
9. Reconstructs digits **3 and 7** using different component counts:
- Shows the original  
- Shows PCA-based reconstructions  
- Shows SVD-based reconstructions  
10. Prints final observations at the end of the analysis.

---

## 2. Files and Folder Structure

- `Analysis.py` – main program file  
- Output files saved to the folder defined in the script:

resultsPath = "D:/Home/Shlokh/Oberoi_International/EE/Results/"

You must **change this path** for your own computer.

Typical output files include:

- `MNIST_SampleDigits.png`
- `MNIST_PCA_vs_SVD_Results.csv`
- `MNIST_PCA_vs_SVD_Comparison.png`
- `MNIST_OriginalDigit_3.png`
- `MNIST_OriginalDigit_7.png`
- `MNIST_PCA_vs_SVD_Reconstructed_3.png`
- `MNIST_PCA_vs_SVD_Reconstructed_7.png`


## 3. Requirements

### Python Version
- Python **3.x**

### Required Libraries

Install the libraries as follows:

pip install numpy pandas matplotlib scikit-learn

##  4. How to Run the Script
Download or clone the project.

Open Analysis.py and edit the resultsPath to a folder that exists on your computer.

Open a terminal in the project folder.
Run:
python Analysis.py
The script will:

- Download MNIST (first time only)
- Print progress in the terminal
- Save graphs and images in your results folder

## 5. How This Relates to My Extended Essay
The code generates experimental data used in my EE:

- The variance explained curves help show how quickly PCA and SVD capture information.
- The accuracy curves show that ~200 components already give strong performance (~87 - 90%).
- The dimensionality reduction graph proves that a large percentage of dimensions can be removed.
- The image reconstructions visually demonstrate how low-rank approximations work.

These results support the conclusion that PCA and SVD behave similarly because of their underlying mathematical equivalence when working with centered data.

## 6. Notes and Limitations
- Only 5,000 samples were used to reduce computation time.
- Logistic Regression is a simple classifier; other models might behave differently.
- PCA assumes linear structure; real datasets might contain non-linear relationships.
- The resultsPath must be manually updated before running.

## 7. Acknowledgements
- Dataset: MNIST (LeCun, Cortes, Burges)
- Libraries: NumPy, pandas, scikit-learn, matplotlib
- Mathematical guidance: Professor Gilbert Strang's MIT 18.06 Linear Algebra lectures
- IB Mathematics AA HL Extended Essay (2025)
