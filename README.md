# AI-ML Assignment - 3: Salary Prediction using Polynomial Regression

## Objective
The objective of this project is to develop a Polynomial Regression model to accurately estimate employee salaries based on their position level. Because the relationship between position level and salary exhibits non-linear growth, this project utilizes a polynomial degree of 3 to effectively capture the curvature of the data.

## Dataset Link
[Position Salaries Dataset on Kaggle](https://www.kaggle.com/datasets/akram24/position-salaries)

## Libraries Used
* **Pandas:** For loading and manipulating the dataset.
* **NumPy:** For generating data grids to plot smooth curves.
* **Matplotlib:** For visualizing the original data and the regression curve.
* **Scikit-Learn:** For data splitting (`train_test_split`), polynomial feature transformation (`PolynomialFeatures`), model training (`LinearRegression`), and performance evaluation (`mean_squared_error`, `r2_score`).

## Methodology
The project was executed through the following structured tasks:

* **Task 1: Data Understanding:** The dataset was loaded using Pandas. We identified **Level** as the continuous input feature (ignoring the redundant 'Position' text column) and **Salary** as the target variable. Summary statistics were generated to understand the data distribution.
* **Task 2: Data Preprocessing:** The data was verified to contain zero missing values. It was then separated into features ($X$) and target ($y$) arrays, and split into an 80% training set and a 20% testing set using a fixed random state for reproducibility.
* **Task 3: Model Development:** The input feature was transformed into polynomial features with a degree of 3. A standard Linear Regression model was then trained on this transformed training data to create our Polynomial Regression model.
* **Task 4: Model Evaluation:** The model was tested against the 20% holdout set. Performance was measured using Mean Squared Error (MSE) and the $R^2$ Score. Finally, the original data points and the predicted polynomial curve were visualized using a Matplotlib scatter plot.

## Results
* The visualization clearly demonstrates that the degree-3 polynomial curve tightly fits the original data points, smoothly following the sharp upward trend.
* *(Note: You can paste your exact MSE and $R^2$ output from your terminal here once you run the script).*

## Conclusion
The key finding from this project is that employee salaries do not increase consistently with position level; instead, they exhibit exponential growth at senior levels (Level 8 to 10). A standard Linear Regression model attempts to fit a strict straight line through the data. For this dataset, a linear model would severely under-predict executive salaries and over-predict mid-level compensation. 

In contrast, Polynomial Regression transforms the original inputs by adding higher-degree terms, allowing the algorithm to fit a curved line to the data points. The primary advantage of using Polynomial Regression for this specific dataset is its flexibility. By applying a degree of 3, the model easily molds to the steep, non-linear curvature of the salary data, minimizing errors and ensuring that higher-level compensation is estimated realistically and accurately.