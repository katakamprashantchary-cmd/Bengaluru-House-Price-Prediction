# Bengaluru House Price Prediction

## Project Overview

I built this project to predict house prices in Bengaluru using Machine Learning.

The main objective was to understand how different property features such as location, total square feet, number of bedrooms, bathrooms, balconies and area type influence house prices.

I started by exploring and cleaning the dataset, performed Exploratory Data Analysis (EDA), handled outliers, engineered useful features and experimented with different regression algorithms.

After comparing the models, I selected a tuned Random Forest Regressor and built an end-to-end web application using Flask, HTML, CSS and JavaScript.

The application allows users to enter property details and get an estimated house price.

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Flask
- HTML
- CSS
- JavaScript
- Git and GitHub

## Dataset

I used the Bengaluru House Price dataset (`Bengaluru_House_Data.csv`).

The original dataset contained 13,320 records and 9 columns.

The features included:

| Column | Description |
|---|---|
| area_type | Type of property area |
| availability | Property availability |
| location | Location of the property |
| size | Number of bedrooms |
| society | Society name |
| total_sqft | Total property area |
| bath | Number of bathrooms |
| balcony | Number of balconies |
| price | House price (target variable) |

I used `price` as the target variable and the remaining relevant property details as input features.

## 1. Data Cleaning and Preprocessing

I first inspected the dataset using Pandas functions such as `head()`, `info()`, `describe()` and `isnull().sum()`.

### Handling Missing Values

I noticed that the `society` column contained a large number of missing values (approximately 5,002 in the inspected data), so I decided to drop it.

I handled the remaining missing values as follows:

- Removed rows with missing `location` and `size`.
- Filled missing `bath` values using the median.
- Filled missing `balcony` values using the median.

After handling missing values, I had 13,303 records.

### Exploring Categorical Features

I inspected the distribution of `area_type`, `availability` and `location`.

The dataset contained 1,217 unique locations before grouping rare locations.

Many locations had very few property records, which could make model training difficult.

I grouped locations having fewer than 10 properties into a common category called `Other`.

This reduced the number of location categories to 238, including `Other`.

I also created an `availability_status` feature to group availability into:

- Ready To Move
- Available Later

## 2. Feature Engineering

### Extracting BHK

The original `size` column contained values such as `2 BHK`, `4 Bedroom` and `1 RK`.

I extracted the numerical bedroom count and created a new feature called `bhk`.

### Converting Total Square Feet

The `total_sqft` column contained different formats, including:

- Normal numerical values
- Ranges such as `1100 - 1200`
- Values with units such as square meters, acres, cents and guntha.

I wrote a custom Python function called `convert_sqft_to_num()` to convert these values into numerical square feet.

For ranges, I used the average of the two values.

I also preserved the original values in `total_sqft_original` for reference.

## 3. Outlier Detection and Handling

Outlier analysis was one of the important parts of this project.

### Square Feet per BHK

I created a feature:

`sqft_per_bhk = total_sqft / bhk`

I used 300 square feet per BHK as a project-specific filtering threshold.

This helped identify properties with unusually small areas relative to their bedroom count.

I identified 748 records below this threshold and removed them.

### Bathroom Analysis

I inspected the relationship between the number of bathrooms and BHK.

I removed 9 records where the number of bathrooms was greater than `bhk + 2`.

### Balcony Analysis

I inspected balcony distributions and decided to retain this feature because there were no obvious values requiring removal.

### Price Analysis

I used the IQR method to examine potential price outliers.

The analysis identified 1,280 potential outliers.

However, I did not automatically remove all high-priced properties because some could represent genuine premium properties.

### Price per Square Foot

I calculated price per square foot using:

`price_per_sqft = price * 100000 / total_sqft`

This calculation assumes that the original price values are in lakhs.

Using the IQR method, I identified:

- 6 low outliers
- 1,000 high outliers

I removed only the 6 low outliers because they were associated with extremely large land-area values and unusually low price-per-square-foot values.

I retained the high outliers after further inspection because they could represent genuine expensive properties.

After these cleaning operations, the final dataset contained 12,540 records.

## 4. Exploratory Data Analysis

I performed EDA to understand the dataset and identify patterns between property features and prices.

Some of the analyses included:

- Distribution of area types.
- Property availability distribution.
- Most common Bengaluru locations.
- BHK distribution.
- Bathroom and balcony distributions.
- Price distribution.
- Price per square foot analysis.
- Price comparison across BHK categories.
- Price comparison across area types.
- Correlation analysis.
- Boxplots and scatter plots for identifying unusual values.

### Correlation Analysis

Some of the observed correlations with house price were:

| Feature | Correlation |
|---|---:|
| price_per_sqft | 0.6884 |
| bath | 0.5197 |
| bhk | 0.4807 |
| total_sqft | 0.3994 |
| balcony | 0.1255 |

These values helped me understand the relationships between the features and the target variable.

## 5. Encoding and Feature Preparation

The final input features were:

- total_sqft
- bath
- balcony
- bhk
- area_type
- availability_status
- location

I used `ColumnTransformer` and `OneHotEncoder` to preprocess categorical features.

For OneHotEncoder, I used:

- `drop='first'`
- `handle_unknown='ignore'`

I kept the numerical features as numerical inputs and encoded the categorical features.

The final encoded dataset had 245 features.

### Train-Test Split

I divided the data into training and testing sets using an 80:20 split.

I used `random_state=42` to make the split reproducible.

| Dataset | Records |
|---|---:|
| Training | 10,032 |
| Testing | 2,508 |
| Total | 12,540 |

The preprocessing transformer was fitted on the training data and then used to transform the test data.

## 6. Model Building

I experimented with different regression algorithms to understand their performance.

### Linear Regression

I first trained a Linear Regression model as a baseline.

Evaluation results:

| Metric | Score |
|---|---:|
| MAE | 44.04 |
| MSE | 11,018.69 |
| RMSE | 104.97 |
| R² Score | 0.4619 |

The model provided a baseline, but it struggled to predict higher-priced properties accurately.

### Random Forest Regressor

Next, I trained a Random Forest Regressor using 100 estimators.

Evaluation results:

| Metric | Score |
|---|---:|
| MAE | 29.84 |
| MSE | 7,047.50 |
| RMSE | 83.95 |
| R² Score | 0.6559 |

Random Forest performed better than Linear Regression across most evaluation metrics.

### Feature Importance

I inspected feature importance to understand which features contributed most to the Random Forest predictions.

The most important features included:

- Total square feet
- Bathrooms
- BHK
- Balconies
- Availability status
- Area type
- Location categories

Total square feet had the highest feature importance, approximately 65.76%.

## 7. Hyperparameter Tuning using GridSearchCV

To improve the Random Forest model, I used `GridSearchCV`.

I experimented with different combinations of:

- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`

I used 5-fold cross-validation and R² as the scoring metric.

### Best Parameters

```python
{
    'max_depth': 25,
    'min_samples_leaf': 1,
    'min_samples_split': 5,
    'n_estimators': 200
}
```

Best cross-validation R² score:

`0.6317`

### Tuned Random Forest Results

| Metric | Score |
|---|---:|
| MAE | 30.05 |
| MSE | 6,926.72 |
| RMSE | 83.23 |
| R² Score | 0.6618 |

The tuned model achieved a better RMSE and R² score than the original Random Forest model.

## 8. Model Comparison

After evaluating all three models, I compared their results.

| Metric | Linear Regression | Random Forest | Tuned Random Forest |
|---|---:|---:|---:|
| MAE | 44.04 | 29.84 | 30.05 |
| MSE | 11,018.69 | 7,047.50 | 6,926.72 |
| RMSE | 104.97 | 83.95 | 83.23 |
| R² | 0.4619 | 0.6559 | 0.6618 |

Based on RMSE and R², I selected the tuned Random Forest model for the final application.

Although the original Random Forest had a slightly lower MAE, the tuned model provided better overall performance based on the other metrics.

## 9. Model Saving and Prediction Pipeline

After selecting the tuned Random Forest model, I saved the trained model and preprocessing transformer using Joblib.

I initially saved them separately and verified that the saved model produced the same prediction as the original model.

Later, I combined the preprocessor and model using Scikit-learn's `Pipeline`.

This allowed me to perform preprocessing and prediction through a single object.

I saved the complete pipeline as:

`house_price_pipeline.pkl`

I tested the saved pipeline independently and confirmed that it produced the same prediction as the original trained model.

## 10. Web Application Development

After completing the ML model, I developed a web application to make the prediction process accessible through a user-friendly interface.

I used Flask for the backend and HTML, CSS and JavaScript for the frontend.

### Technologies and Responsibilities

| Technology | Purpose |
|---|---|
| Flask | Backend and routing |
| HTML | Input form |
| CSS | Website styling |
| JavaScript | Input validation |
| Pandas | Preparing input data |
| Joblib | Loading the saved pipeline |
| Scikit-learn | House price prediction |

### Application Features

- Input for total square feet.
- BHK selection.
- Bathroom and balcony details.
- Area type selection.
- Availability status selection.
- Dynamic location dropdown containing 238 trained location categories.
- Basic JavaScript input validation.
- Separate prediction result page.
- Estimated property price displayed in lakhs.

### How the Application Works

1. The user enters property details through the HTML form.
2. JavaScript performs basic input validation.
3. Flask receives the submitted information.
4. Pandas converts the input into a DataFrame.
5. The saved ML pipeline automatically performs preprocessing.
6. The tuned Random Forest model predicts the property price.
7. Flask displays the predicted price on the result page.

### Sample Prediction

I tested the application using the following property details:

| Feature | Value |
|---|---|
| Total square feet | 1500 |
| BHK | 3 |
| Bathrooms | 3 |
| Balconies | 2 |
| Area type | Super built-up Area |
| Availability | Ready To Move |
| Location | Whitefield |

**Predicted House Price: 87.27 Lakhs**

The price interpretation assumes that the original dataset's target variable is measured in lakhs.

## 11. Project Structure

```text
Bengaluru-House-Price-Prediction/
│
├── data/
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── static/
│   ├── style.css
│   └── script.js
│
├── reads.py
├── app.py
├── house_price_pipeline.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## 12. Running the Project Locally

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
```

### Step 2: Navigate to the Project Folder

```bash
cd Bengaluru-House-Price-Prediction
```

### Step 3: Install Dependencies

```bash
python3.12 -m pip install -r requirements.txt
```

### Step 4: Run the Flask Application

```bash
python3.12 app.py
```

### Step 5: Open the Application

Visit:

```text
http://127.0.0.1:5000/
```

Enter the property details and click the Predict Price button.

## 13. What I Learned

While working on this project, I gained practical experience in:

- Data cleaning and preprocessing.
- Handling missing values.
- Exploratory Data Analysis.
- Feature engineering.
- Outlier detection using the IQR method.
- One-hot encoding.
- ColumnTransformer and Scikit-learn Pipeline.
- Training and evaluating regression models.
- Hyperparameter tuning using GridSearchCV.
- Cross-validation.
- Saving and loading ML models using Joblib.
- Connecting an ML model with a Flask backend.
- Building a frontend using HTML, CSS and JavaScript.
- Creating an end-to-end machine learning application.

## Conclusion

This project helped me understand the complete workflow of a Machine Learning project, starting from raw data and ending with a working web application.

Instead of stopping after training a model, I also worked on making the model accessible through a user interface where users can enter property details and receive predictions.

I look forward to improving this project further and learning more about deploying Machine Learning applications in real-world environments.