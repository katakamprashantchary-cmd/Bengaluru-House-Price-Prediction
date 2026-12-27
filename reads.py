import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
df = pd.read_csv("/Users/prashanth./Desktop/House-price-prediction/data/Bengaluru_House_Data.csv")
############## analysis of dataest #################
print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.isnull().sum())

X=df.drop('price',axis=1)
y=df['price']

print('input features:')
print(X.head())

print("target variable:")
print(y.head())

############## cleaning dataset #################
df = df.drop('society', axis=1)
print(df.head())

X = df.drop('price', axis=1)
y = df['price']

print('input features:')
print(X.head())

print("target variable:")
print(y.head())

print(df.isnull().sum())

# Remove rows with missing location and size

df = df.dropna(subset=['location', 'size'])

# Fill missing bath values with median

df['bath'] = df['bath'].fillna(df['bath'].median())

# Fill missing balcony values with median

df['balcony'] = df['balcony'].fillna(df['balcony'].median())

# Check missing values again

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nUpdated dataset shape:")
print(df.shape)

##################### EDA-exploratory data anslysis #######################
print(df['area_type'].value_counts())
print(df['availability'].value_counts())
print(df['location'].value_counts())
print(df['size'].value_counts())

df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))
print(df[['size', 'bhk']].head(10))
print(df['total_sqft'].unique()[:30])
####### coversion of total_sqft to min max ranges
print(df[df['total_sqft'].str.contains('-', na=False)]['total_sqft'].head(20))

############# conversion of total_sqft to valid unit numbers
def convert_sqft_to_num(x):
    x = str(x).strip()
    # Conversion factors
    conversion = {
        'sq. meter': 10.7639,
        'sq. yards': 9,
        'acres': 43560,
        'cents': 435.6,
        'guntha': 1089,
        'grounds': 2400,
        'perch': 272.25
    }
    # Handle ranges
    tokens = x.split('-')
    if len(tokens) == 2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except ValueError:
            return None
    # Handling  values with units
    import re
    match = re.match(r'^([\d.]+)\s*(.*)$', x)
    if match:
        value = float(match.group(1))
        unit = match.group(2).strip().lower()
        if unit == '':
            return value
        for key, factor in conversion.items():
            if unit == key:
                return value * factor
    return None
df['total_sqft_original'] = df['total_sqft'].copy()
df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)
print(df[['total_sqft_original', 'total_sqft']].head(20))
print("Remaining missing values:",
      df['total_sqft'].isnull().sum())
print(df.loc[
    df['total_sqft_original'].astype(str).str.contains(
        'Sq. Meter|Sq. Yards|Acres|Cents|Guntha|Grounds|Perch',
        case=False,
        regex=True
    ),
    ['total_sqft_original', 'total_sqft']
].to_string())
print("Missing total_sqft:",
      df['total_sqft'].isnull().sum())
print(df['total_sqft'].describe())

###### outlier detection in total_sqft feature by visualization
# plt.figure(figsize=(10, 5))
# plt.boxplot(df['total_sqft'])
# plt.title('Outlier Detection in Total Square Feet')
# plt.ylabel('Total Square Feet')
# plt.show()

print(
    df.nlargest(20, 'total_sqft')[
        ['location', 'size', 'bhk',
         'total_sqft_original', 'total_sqft', 'price']
    ].to_string(index=False)
)

df['sqft_per_bhk'] = df['total_sqft'] / df['bhk']
print(
    df[['total_sqft', 'bhk', 'sqft_per_bhk']]
    .head(20)
)
############ finding suspicious properties
print(
    df[df['sqft_per_bhk'] < 300][
        ['location', 'size', 'total_sqft',
         'bhk', 'sqft_per_bhk']
    ].head(20)
)

print(
    "Properties below 300 sqft per BHK:",
    len(df[df['sqft_per_bhk'] < 300])
)
print(
    "Total properties:",
    len(df)
)
print(
    df[df['sqft_per_bhk'] < 300][
        ['location', 'size', 'total_sqft',
         'bhk', 'sqft_per_bhk', 'price']
    ].sort_values('sqft_per_bhk').head(30).to_string(index=False)
)
######## Removing properties with less than 300 sqft per BHK
df = df[df['sqft_per_bhk'] >= 300].copy()
print("Updated dataset shape:", df.shape)
print("Remaining suspicious properties:",
      len(df[df['sqft_per_bhk'] < 300]))
print(df['bhk'].value_counts().sort_index())
print(df['bhk'].describe())
print(
    df[df['bhk'] > 10][
        ['location', 'size', 'bhk',
         'total_sqft', 'sqft_per_bhk', 'price']
    ].to_string(index=False)
)
########## bathroom analysis
print(df['bath'].describe())
print("\nProperties with unusually high bathrooms:")
print(
    df[df['bath'] > df['bhk'] + 2][
        ['location', 'bhk', 'bath', 'total_sqft', 'price']
    ].to_string(index=False)
)
df = df[df['bath'] <= df['bhk'] + 2].copy()
print("Updated dataset shape:", df.shape)

########## balcony analysis
print(df['balcony'].describe())
print("\nBalcony distribution:")
print(df['balcony'].value_counts().sort_index())

######### inspecting target variable "y"(price)
# print(df['price'].describe())
# plt.figure(figsize=(8, 5))
# plt.boxplot(df['price'])
# plt.title('Boxplot of House Prices')
# plt.ylabel('Price')
# plt.show()

######### calculating IQR for target variable y
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)
outliers = df[
    (df['price'] < lower_limit) |
    (df['price'] > upper_limit)
]
print("Number of potential outliers:", len(outliers))

########## inspecting most expensive properties that are causing outliers
high_price_properties = df[df['price'] > upper_limit]
print(
    high_price_properties[
        ['location', 'bhk', 'bath', 'total_sqft', 'price']
    ]
    .sort_values(by='price', ascending=False)
    .head(20)
    .to_string(index=False)
)
print(high_price_properties['price'].describe())
########## calculating price for sqft and inspecting 20 properties 
df['price_per_sqft'] = (
    df['price'] * 100000 / df['total_sqft']
)
print(df['price_per_sqft'].describe())
print(
    df.sort_values(
        by='price_per_sqft',
        ascending=False
    )[
        ['location', 'bhk', 'total_sqft',
         'price', 'price_per_sqft']
    ].head(20).to_string(index=False)
)
############ calculting IQR for price_per_sqft
Q1_ps = df['price_per_sqft'].quantile(0.25)
Q3_ps = df['price_per_sqft'].quantile(0.75)
IQR_ps = Q3_ps - Q1_ps
lower_ps = Q1_ps - 1.5 * IQR_ps
upper_ps = Q3_ps + 1.5 * IQR_ps
print("Q1:", Q1_ps)
print("Q3:", Q3_ps)
print("IQR:", IQR_ps)
print("Lower limit:", lower_ps)
print("Upper limit:", upper_ps)
price_outliers = df[
    (df['price_per_sqft'] < lower_ps) |
    (df['price_per_sqft'] > upper_ps)
]
print("Potential price-per-sqft outliers:", len(price_outliers))
############# inspecting the 20 lowest price-per-square-foot properties
print(
    df.sort_values('price_per_sqft')[
        ['location', 'bhk', 'total_sqft',
         'price', 'price_per_sqft']
    ].head(20).to_string(index=False)
)

low_outliers = df[df['price_per_sqft'] < lower_ps]
high_outliers = df[df['price_per_sqft'] > upper_ps]
print("Low outliers:", len(low_outliers))
print("High outliers:", len(high_outliers))
########### inspecting the 20 highest price-per-square-foot properties
print(
    df.sort_values(
        by='price_per_sqft',
        ascending=False
    )[
        ['location', 'bhk', 'total_sqft',
         'price', 'price_per_sqft']
    ].head(20).to_string(index=False)
)
############# inspecting low outliers in price
print(
    low_outliers[
        ['location', 'bhk', 'total_sqft',
         'price', 'price_per_sqft']
    ].to_string(index=False)
)
########### removing six records which have low price outliers
df = df[df['price_per_sqft'] >= lower_ps].copy()
print("Updated dataset shape:", df.shape)
print("Remaining low outliers:",
      len(df[df['price_per_sqft'] < lower_ps]))
########### investigating high price outliers
print(
    df.groupby('bhk')['price_per_sqft']
    .agg(['count', 'mean', 'median', 'min', 'max'])
    .round(2)
)

########## Visualizing price per sqft by BHK
# main_bhk = df[df['bhk'].between(1, 5)]
# plt.figure(figsize=(10, 6))
# main_bhk.boxplot(
#     column='price_per_sqft',
#     by='bhk'
# )
# plt.title('Price per Sqft Distribution by BHK')
# plt.suptitle('')
# plt.xlabel('Number of Bedrooms (BHK)')
# plt.ylabel('Price per Sqft')
# plt.show()

############# IQR boundary for each BHK group
bhk_limits = {}
for bhk in range(1, 6):
    group = df[df['bhk'] == bhk]['price_per_sqft']
    Q1 = group.quantile(0.25)
    Q3 = group.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    bhk_limits[bhk] = (lower, upper)
    print(f"\n{bhk} BHK")
    print("Lower limit:", round(lower, 2))
    print("Upper limit:", round(upper, 2))

########### counting outliers in each BHK group
for bhk, (lower, upper) in bhk_limits.items():
    group = df[df['bhk'] == bhk]
    low_count = len(
        group[group['price_per_sqft'] < lower]
    )
    high_count = len(
        group[group['price_per_sqft'] > upper]
    )
    print(f"\n{bhk} BHK")
    print("Low outliers:", low_count)
    print("High outliers:", high_count)
    print("Total outliers:", low_count + high_count)    

############ inspecting 3BHK high outliers & location frequency followed
lower, upper = bhk_limits[3]
bhk3_high = df[
    (df['bhk'] == 3) &
    (df['price_per_sqft'] > upper)
]
print(
    bhk3_high[
        ['location', 'bhk', 'total_sqft',
         'price', 'price_per_sqft']
    ]
    .sort_values('price_per_sqft', ascending=False)
    .head(20)
    .to_string(index=False)
)
location_analysis = (
    bhk3_high.groupby('location')
    .agg(
        high_outlier_count=('price_per_sqft', 'count'),
        average_price_per_sqft=('price_per_sqft', 'mean')
    )
    .sort_values(
        by='high_outlier_count',
        ascending=False
    )
)
print(location_analysis.head(20))
print(
    df[df['location'].isin(bhk3_high['location'])]['location']
    .value_counts()
    .head(20)
)

############ Calculate location-wise median price per sqft
df['location_median_price'] = (
    df.groupby('location')['price_per_sqft']
    .transform('median')
)
df['price_ratio'] = (
    df['price_per_sqft'] /
    df['location_median_price']
)
print(
    df[df['bhk'] == 3][
        ['location', 'price_per_sqft',
         'location_median_price', 'price_ratio']
    ]
    .sort_values('price_ratio', ascending=False)
    .head(20)
    .to_string(index=False)
)

########## calculate the correct location-wise median
bhk3 = df[df['bhk'] == 3].copy()
bhk3['location_median'] = (
    bhk3.groupby('location')['price_per_sqft']
    .transform('median')
)
bhk3['location_count'] = (
    bhk3.groupby('location')['price_per_sqft']
    .transform('count')
)
bhk3['price_ratio'] = (
    bhk3['price_per_sqft'] /
    bhk3['location_median']
)
# Consider locations with at least 5 properties
result = bhk3[bhk3['location_count'] >= 5]
print(
    result.sort_values(
        'price_ratio',
        ascending=False
    )[
        ['location', 'total_sqft', 'price',
         'price_per_sqft', 'location_median',
         'location_count', 'price_ratio']
    ].head(20).to_string(index=False)
)

########### Investigate extreme price ratios
extreme_3bhk = result[result['price_ratio'] > 3]
print("Number of extreme records:", len(extreme_3bhk))
print(
    extreme_3bhk[
        ['location', 'total_sqft', 'price',
         'price_per_sqft', 'location_median',
         'location_count', 'price_ratio']
    ]
    .sort_values('price_ratio', ascending=False)
    .to_string(index=False)
)
########### Inspect the 16 records in more detail
print(
    extreme_3bhk[
        [
            'location',
            'size',
            'total_sqft',
            'total_sqft_original',
            'bath',
            'balcony',
            'price',
            'price_per_sqft',
            'location_median',
            'price_ratio'
        ]
    ].sort_values('price_ratio', ascending=False).to_string(index=False)
)

########## Checking whether these are statistical outliers within their locations
location_outliers = []
for location, group in bhk3.groupby('location'):
    if len(group) < 5:
        continue
    Q1 = group['price_per_sqft'].quantile(0.25)
    Q3 = group['price_per_sqft'].quantile(0.75)
    IQR = Q3 - Q1
    upper_limit = Q3 + 1.5 * IQR
    outliers = group[group['price_per_sqft'] > upper_limit]
    location_outliers.append(outliers)
location_outliers_df = pd.concat(location_outliers)
print("Location-wise IQR outliers:", len(location_outliers_df))
print(
    location_outliers_df[
        ['location', 'total_sqft', 'price', 'price_per_sqft']
    ].sort_values('price_per_sqft', ascending=False).head(20)
)

########## inspecting 187 outlier records
print(
    location_outliers_df['location']
    .value_counts()
    .head(20)
)
######### checking outlier percentage by location
outlier_counts = location_outliers_df['location'].value_counts()
total_counts = bhk3['location'].value_counts()
outlier_summary = pd.DataFrame({
    'total_properties': total_counts,
    'outlier_properties': outlier_counts
}).fillna(0)
outlier_summary['outlier_properties'] = (
    outlier_summary['outlier_properties'].astype(int)
)
outlier_summary['outlier_percentage'] = (
    outlier_summary['outlier_properties']
    / outlier_summary['total_properties'] * 100
)
print(
    outlier_summary[outlier_summary['outlier_properties'] > 0]
    .sort_values('outlier_percentage', ascending=False)
    .head(20)
)

########### Check the remaining feature relationships
correlation = df[
    ['total_sqft', 'bath', 'balcony', 'bhk', 'price', 'price_per_sqft']
].corr()
print(correlation['price'].sort_values(ascending=False))

############ Visualize feature relationships
# plt.figure(figsize=(8, 5))
# plt.scatter(df['total_sqft'], df['price'], alpha=0.5)
# plt.xlabel('Total Square Feet')
# plt.ylabel('Price')
# plt.title('Total Square Feet vs House Price')
# # plt.show()

# plt.figure(figsize=(8, 5))
# plot_df = df[df['total_sqft'] < 10000]
# plt.scatter(
#     plot_df['total_sqft'],
#     plot_df['price'],
#     alpha=0.4
# )
# plt.xlabel('Total Square Feet')
# plt.ylabel('Price')
# plt.title('Total Square Feet vs House Price (Below 10,000 sqft)')
# plt.show()

########## Visualize BHK vs Price
# plt.figure(figsize=(8, 5))
# plt.scatter(df['bhk'], df['price'], alpha=0.4)
# plt.xlabel('Number of BHK')
# plt.ylabel('Price')
# plt.title('BHK vs House Price')
# # plt.show()

# ########## Compare average price across BHK categories
# bhk_avg_price = df.groupby('bhk')['price'].mean()
# plt.figure(figsize=(9, 5))
# bhk_avg_price.plot(kind='bar')
# plt.xlabel('Number of BHK')
# plt.ylabel('Average Price')
# plt.title('Average House Price by BHK')
# plt.xticks(rotation=0)
# plt.show()

########### Compare mean vs median
bhk_price_summary = df.groupby('bhk')['price'].agg(
    ['count', 'mean', 'median']
)
print(bhk_price_summary.round(2))

########### examining area_type
print(df.groupby('area_type')['price'].agg(
    ['count', 'mean', 'median']
).round(2))

########### Availability vs House Price
print(df.groupby('availability')['price'].agg(
    ['count', 'mean', 'median']
).round(2).sort_values('mean', ascending=False).head(15))

########### Checking Ready To Move vs Other Properties
df['availability_status'] = df['availability'].apply(
    lambda x: 'Ready To Move'
    if x == 'Ready To Move'
    else 'Available Later'
)
print(
    df.groupby('availability_status')['price'].agg(
        ['count', 'mean', 'median']
    ).round(2)
)

########## Location analysis — high cardinality
print("Total unique locations:", df['location'].nunique())

print("\nTop 20 locations:")
print(df['location'].value_counts().head(20))
print("\nLocation frequency distribution:")
print(df['location'].value_counts().describe())

############# Identifying  rare locations
location_counts = df['location'].value_counts()
rare_locations = location_counts[location_counts < 10]
print("Total rare locations:", len(rare_locations))
print(
    "Properties belonging to rare locations:",
    rare_locations.sum()
)
print(
    "Percentage of dataset:",
    round(rare_locations.sum() / len(df) * 100, 2),
    "%"
)

############ Calculate remaining location categories
common_locations = location_counts[location_counts >= 10]
print("Locations with 10 or more properties:", len(common_locations))
print("Properties in common locations:", common_locations.sum())
print(
    "Percentage of dataset:",
    round(common_locations.sum() / len(df) * 100, 2),
    "%"
)

location_counts = df['location'].value_counts()
common_locations = location_counts[
    location_counts >= 10
].index
df['location'] = df['location'].apply(
    lambda x: x if x in common_locations else 'Other'
)
print("Unique locations after grouping:", df['location'].nunique())
print("\nLocation counts:")
print(df['location'].value_counts().head(10))

######## identifying all categorical columns still present in dataframe before encoding
print(df.select_dtypes(include=['object', 'str']).columns.tolist())

######### Checking categorical values
print("Area types:")
print(df['area_type'].value_counts())
print("\nAvailability status:")
print(df['availability_status'].value_counts())
print("\nLocation categories:", df['location'].nunique())

######### one-hot encoding
from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)
area_encoded = encoder.fit_transform(
    df[['area_type']]
)
print("Encoded shape:", area_encoded.shape)
print("\nCategories:")
print(encoder.categories_)
print("\nFirst 5 encoded rows:")
print(area_encoded[:5])

########## Encoding all categorical features
categorical_columns = [
    'area_type',
    'availability_status',
    'location'
]
encoder = OneHotEncoder(
    drop='first',
    sparse_output=False,
    handle_unknown='ignore'
)
encoded_data = encoder.fit_transform(
    df[categorical_columns]
)
print("Encoded shape:", encoded_data.shape)
for column, categories in zip(
    categorical_columns,
    encoder.categories_
):
    print(f"\n{column}: {len(categories)} categories")

########### Preparing numerical features
numerical_columns = df.select_dtypes(
    include=['number']
).columns.tolist()
print("Numerical columns:")
print(numerical_columns)
print("\nNumerical feature count:", len(numerical_columns))

########## Defining our numerical features
numerical_features = [
    'total_sqft',
    'bath',
    'balcony',
    'bhk'
]
target = 'price'
X_numerical = df[numerical_features]
y = df[target]
print("X shape:", X_numerical.shape)
print("y shape:", y.shape)
print("\nInput features:")
print(X_numerical.head())

########## Combining numerical and categorical features
categorical_features = [
    'area_type',
    'availability_status',
    'location'
]
X = df[numerical_features + categorical_features]
y = df['price']
print("Complete X shape:", X.shape)
print("Target y shape:", y.shape)
print("\nFeature columns:")
print(X.columns.tolist())

########################################## Train-Test Split ############################################
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

###################################### Preprocessing Pipeline #######################################
from sklearn.compose import ColumnTransformer
numerical_features = [
    'total_sqft',
    'bath',
    'balcony',
    'bhk'
]
categorical_features = [
    'area_type',
    'availability_status',
    'location'
]
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(
            drop='first',
            handle_unknown='ignore'
        ), categorical_features)
    ]
)
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)

######################################### Linear Regression #########################################
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train_processed, y_train)
print("Linear Regression model trained successfully!")

###################################### Predict house prices #####################################
y_pred = model.predict(X_test_processed)
print("First 10 actual prices:")
print(y_test.head(10).values)
print("\nFirst 10 predicted prices:")
print(y_pred[:10])

###################################### Evaluate model performance #####################################
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("Model Evaluation Results")
print("------------------------")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

################################# Visualising actual vs predicted prices ###############################
# plt.figure(figsize=(8, 5))
# plt.scatter(y_test, y_pred, alpha=0.5)
# plt.plot(
#     [y_test.min(), y_test.max()],
#     [y_test.min(), y_test.max()],
#     'r--'
# )
# plt.xlabel('Actual Prices')
# plt.ylabel('Predicted Prices')
# plt.title('Actual vs Predicted House Prices')
# plt.show()

################################## Training Random Forest Regression ###############################
from sklearn.ensemble import RandomForestRegressor
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_processed, y_train)
print("Random Forest model trained successfully!")

############################# Making predictions and evaluating it ###################################

rf_pred = rf_model.predict(X_test_processed)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)
print("Random Forest Evaluation")
print("------------------------")
print("MAE:", round(rf_mae, 2))
print("MSE:", round(rf_mse, 2))
print("RMSE:", round(rf_rmse, 2))
print("R2 Score:", round(rf_r2, 4))

comparison = pd.DataFrame({
    'Actual Price': y_test.values[:20],
    'Predicted Price': rf_pred[:20]
})
comparison['Difference'] = (
    comparison['Actual Price'] - comparison['Predicted Price']
)
print(comparison.round(2))

################ random forest graphical comparison
# plt.figure(figsize=(8, 5))
# plt.scatter(y_test, rf_pred, alpha=0.5)
# plt.plot(
#     [y_test.min(), y_test.max()],
#     [y_test.min(), y_test.max()],
#     color='red',
#     linestyle='--',
#     label='Perfect Prediction'
# )
# plt.xlabel('Actual Prices')
# plt.ylabel('Predicted Prices')
# plt.title('Actual vs Predicted House Prices - Random Forest')
# plt.legend()
# # plt.show()

####################################### Feature Importance ######################################
feature_names = preprocessor.get_feature_names_out()
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf_model.feature_importances_
})
importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)
print(importance_df.head(20))

################################# visualising Feature Importance ##############################
# top_features = importance_df.head(15).sort_values(
#     by='Importance'
# )
# plt.figure(figsize=(10, 7))
# plt.barh(
#     top_features['Feature'],
#     top_features['Importance']
# )
# plt.xlabel('Feature Importance')
# plt.ylabel('Features')
# plt.title('Top 15 Important Features - Random Forest')
# plt.tight_layout()
# plt.show()

####################################### GridSearchCV ######################################
from sklearn.model_selection import GridSearchCV
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 15, 25],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}
grid_search = GridSearchCV(
    estimator=RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_processed, y_train)
print("Best Parameters:", grid_search.best_params_)
print("Best CV R2 Score:", grid_search.best_score_)

############################ Training and evaluating the tuned model ###############################
best_rf_model = grid_search.best_estimator_
best_rf_pred = best_rf_model.predict(X_test_processed)
best_mae = mean_absolute_error(y_test, best_rf_pred)
best_mse = mean_squared_error(y_test, best_rf_pred)
best_rmse = np.sqrt(best_mse)
best_r2 = r2_score(y_test, best_rf_pred)
print("Tuned Random Forest Evaluation")
print("--------------------------------")
print("MAE:", round(best_mae, 2))
print("MSE:", round(best_mse, 2))
print("RMSE:", round(best_rmse, 2))
print("R2 Score:", round(best_r2, 4))

######################## visualized comparison of scores of different models ######################
# comparison_df = pd.DataFrame({
#     'Model': [
#         'Linear Regression',
#         'Random Forest',
#         'Tuned Random Forest'
#     ],
#     'MAE': [mae, rf_mae, best_mae],
#     'RMSE': [rmse, rf_rmse, best_rmse],
#     'R2 Score': [r2, rf_r2, best_r2]
# })
# print(comparison_df.round(4))
# comparison_df.set_index('Model')[['MAE', 'RMSE', 'R2 Score']].plot(
#     kind='bar',
#     figsize=(10, 5),
#     subplots=True,
#     layout=(1, 3),
#     legend=False,
#     title=['MAE Comparison', 'RMSE Comparison', 'R2 Comparison']
# )
# plt.tight_layout()
# plt.show()

################################# cross validation ######################################
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(
    best_rf_model,
    X_train_processed,
    y_train,
    cv=5,
    scoring='r2',
    n_jobs=-1
)
print("Cross-validation R2 scores:", cv_scores)
print("Mean CV R2:", round(cv_scores.mean(), 4))
print("Standard deviation:", round(cv_scores.std(), 4))

############################## Saving our best mode #################################
import joblib
final_model = best_rf_model
# joblib.dump(final_model, 'house_price_model.pkl')
# joblib.dump(preprocessor, 'preprocessor.pkl')
print("Model and preprocessor saved successfully!")

############################## Creating a prediction function ###############################
def predict_house_price(
    total_sqft,
    bath,
    balcony,
    bhk,
    area_type,
    availability_status,
    location
):
    input_data = pd.DataFrame([{
        'total_sqft': total_sqft,
        'bath': bath,
        'balcony': balcony,
        'bhk': bhk,
        'area_type': area_type,
        'availability_status': availability_status,
        'location': location
    }])
    processed_data = preprocessor.transform(input_data)
    predicted_price = best_rf_model.predict(processed_data)
    return predicted_price[0]
price = predict_house_price(
    total_sqft=1500,
    bath=3,
    balcony=2,
    bhk=3,
    area_type='Super built-up  Area',
    availability_status='Ready To Move',
    location='Whitefield'
)
print("Predicted House Price:", round(price, 2))

########################### testing saved model independently #############################
input_data = pd.DataFrame([{
    'total_sqft': 1500,
    'bath': 3,
    'balcony': 2,
    'bhk': 3,
    'area_type': 'Super built-up  Area',
    'availability_status': 'Ready To Move',
    'location': 'Whitefield'
}])
loaded_model = joblib.load('house_price_model.pkl')
loaded_preprocessor = joblib.load('preprocessor.pkl')
processed_data = loaded_preprocessor.transform(input_data)
loaded_prediction = loaded_model.predict(processed_data)
print("Loaded model prediction:", round(loaded_prediction[0], 2))

#################### Combining the preprocessor and Random Forest model ###################
from sklearn.pipeline import Pipeline
house_price_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', best_rf_model)
])
pipeline_prediction = house_price_pipeline.predict(input_data)
print("Pipeline prediction:", round(pipeline_prediction[0], 2))

########################## saving complete pipeline in one file ##############################
joblib.dump(house_price_pipeline, 'house_price_pipeline.pkl')
print("Complete pipeline saved successfully!")

