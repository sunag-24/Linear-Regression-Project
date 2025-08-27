# Linear Regression: Predicting Student Marks

This project demonstrates **Linear Regression using Gradient Descent** in Python to predict student marks based on study hours.  
It includes code for training, animation of the fitting process, and visualization of results, all using a real-world dataset.

---

## 📂 Files

| File/Folder         | Description                                             |
|---------------------|--------------------------------------------------------|
| `Linear-Rgression-2.ipynb` | Source notebook with all code steps                |
| `Studyhours.csv`    | Dataset: "StudyHours" vs. "Marks" for students         |
| `README.md`         | This project documentation                             |

---

## 📊 Project Overview

- Loads and visualizes the dataset
- Implements Linear Regression with **Gradient Descent** from scratch (using Numpy)
- Standardizes features for stable convergence
- Animates both the regression line fitting and loss minimization over epochs
- Visualizes loss curves, residuals, final fit, and more

---

## ⚡ Quickstart

### 1. Clone Repository

### 2. Install Requirements

Make sure you have Python 3.7+ installed.

Install dependencies (run in terminal):


### 3. Dataset

Ensure `Studyhours.csv` is in the same directory as your notebook or script.

### 4. Run the Code

**Option 1:** In Jupyter Notebook

- Open `Linear-Rgression-2.ipynb` in Jupyter
- Run all cells in order to see outputs and interactive animation

**Option 2:** In VS Code / Any Python IDE

- Copy notebook code into a `.py` file (keeping `Studyhours.csv` present)
- Run the code to generate and see the animated training & plots

---

## 📁 Dataset

The data is in `Studyhours.csv`:

| Column       | Description                                  |
|--------------|----------------------------------------------|
| StudyHours   | Number of hours studied by the student       |
| Marks        | Marks/score obtained on the exam             |

---

## 🎯 Features

- Data loading, inspection, and basic statistics
- Feature scaling (StandardScaler)
- Implementation of Linear Regression from scratch (no sklearn regression)
- Gradient Descent Training Loop with history tracking
- **Animation:** Visualizes how the regression line and loss evolve per epoch
- Final model fit, residual and prediction analysis
- Clean visualizations throughout (matplotlib)

---

## 💻 Output

- Plots and animations showing how the regression line fits the data over time
- Loss curve showing model improvement
- Final prediction and residuals visualization

---

## 🏗️ Folder Structure

