## EXNO-3-DS

## NAME:MADHUSHRI
## REG NO:212224040178
# AIM:
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

# ALGORITHM:
STEP 1:Read the given Data.

STEP 2:Clean the Data Set using Data Cleaning Process.

STEP 3:Apply Feature Encoding for the feature in the data set.

STEP 4:Apply Feature Transformation for the feature in the data set.


STEP 5:Save the data to the file.

# FEATURE ENCODING:
1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.
2. Label Encoding
Label encoding is a simple and straight forward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called Label.
3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in the only log(base 2)ⁿ features.
4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

# Methods Used for Data Transformation:
  # 1. FUNCTION TRANSFORMATION
• Log Transformation
• Reciprocal Transformation
• Square Root Transformation
• Square Transformation
  # 2. POWER TRANSFORMATION
• Boxcox method
• Yeojohnson method

# CODING AND OUTPUT:
```
import pandas as pd

df = pd.read_csv("/content/Encoding Data.csv")
df
```       

<img width="473" height="512" alt="image" src="https://github.com/user-attachments/assets/0ec71add-a0dc-41e0-b5d0-a907329854f0" />

```
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

pm = ['Cold', 'Warm', 'Hot']
e1 = OrdinalEncoder(categories=[pm])
e1.fit_transform(df[["ord_2"]])
```

<img width="772" height="327" alt="image" src="https://github.com/user-attachments/assets/33c931ea-dffb-4c16-8928-7cdeff35b938" />

```
df['ordinal_result'] = e1.fit_transform(df[["ord_2"]])
df
```

<img width="757" height="472" alt="image" src="https://github.com/user-attachments/assets/1099451d-a23d-43ce-aa26-d29d3f14bacc" />

```
le = LabelEncoder()
dfc = df.copy()
dfc['ord_2'] = le.fit_transform(dfc['ord_2'])
dfc
```


<img width="683" height="510" alt="image" src="https://github.com/user-attachments/assets/e8a60e83-32b3-49ff-a542-8d4f935d8074" />



```
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False)
df2 = df.copy()
enc = pd.DataFrame(ohe.fit_transform(df2[['nom_0']]))
df2 = pd.concat([df2, enc], axis=1)
df2
```


<img width="652" height="572" alt="image" src="https://github.com/user-attachments/assets/21700738-449f-40b4-a4a7-f42a3789f8ae" />


```
pd.get_dummies(df2, columns=["nom_0"])
```


<img width="902" height="440" alt="image" src="https://github.com/user-attachments/assets/03d57cb4-9bad-42be-92d2-de65e9f4fb03" />

```
!pip install --upgrade category_encoders
```


<img width="1385" height="375" alt="image" src="https://github.com/user-attachments/assets/102be0b1-a64b-4d83-8d01-9f7e88c88481" />



```
from category_encoders import BinaryEncoder

df = pd.read_csv("/content/data.csv")
be = BinaryEncoder(cols=['Ord_1'])
nd = be.fit_transform(df[['Ord_1']])
fb = pd.concat([df, nd], axis=1)
fb
```

<img width="912" height="410" alt="image" src="https://github.com/user-attachments/assets/f91a0135-3c1d-4d71-a39e-7f308de1469e" />


```
from category_encoders import TargetEncoder

te = TargetEncoder()
cc = df.copy()
new = te.fit_transform(X=cc["City"], y=cc["Target"])
new.columns = ['City_encoded']
cc = pd.concat([cc, new], axis=1)
cc
```

<img width="737" height="393" alt="image" src="https://github.com/user-attachments/assets/e0d1dbf5-3b56-4eef-831b-8eead06e4be2" />




```
import pandas as pd
from scipy import stats
import numpy as np

df = pd.read_csv("/content/Data_to_Transform.csv")
df
```

<img width="1003" height="605" alt="image" src="https://github.com/user-attachments/assets/90a7cb00-a233-4ab9-aa05-ee3557306e05" />

```
df.skew()
```

<img width="397" height="272" alt="image" src="https://github.com/user-attachments/assets/af7e787d-c823-466f-a8cf-56317673c310" />

```
np.log(df["Highly Positive Skew"] + 1)
```
<img width="535" height="546" alt="image" src="https://github.com/user-attachments/assets/a8a32781-61a7-4fe9-aba4-c5b513b2cf24" />

```
np.reciprocal(df["Moderate Negative Skew"])
```
<img width="532" height="560" alt="image" src="https://github.com/user-attachments/assets/b33031f1-eee3-49cf-8493-4191f4658647" />

```
np.sqrt(df["Moderate Positive Skew"])
```

<img width="452" height="545" alt="image" src="https://github.com/user-attachments/assets/c50bb839-fb81-4075-8307-97bb8e20cd7b" />

```
np.square(df["Moderate Positive Skew"])
```

<img width="523" height="546" alt="image" src="https://github.com/user-attachments/assets/367f7ee6-5090-4901-af18-950a7751811c" />

```
df["Moderate Positive Skew_boxcox"], parameters = stats.boxcox(df["Moderate Positive Skew"])
df.skew()
```

<img width="920" height="332" alt="image" src="https://github.com/user-attachments/assets/2662df88-6f2c-4183-9fd3-f213eb4d5ac2" />

```
df["Highly Negative Skew_yeojohnson"], parameters = stats.yeojohnson(df["Highly Negative Skew"])
df.skew()
```

<img width="881" height="360" alt="image" src="https://github.com/user-attachments/assets/3b366ab4-d6ed-41ec-93b7-277f91eb53ae" />

```
df["Moderate Negative Skew_yeojohnson"], parameters = stats.yeojohnson(df["Moderate Negative Skew"])
df.skew()
```
<img width="975" height="402" alt="image" src="https://github.com/user-attachments/assets/8b086523-2410-41aa-a9e8-d6fdfe602016" />

```
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import scipy.stats as stats

sm.qqplot(df["Highly Negative Skew"], line='45')
plt.show()
```

<img width="887" height="665" alt="image" src="https://github.com/user-attachments/assets/47a50f10-02a2-48e4-92a9-c6df0339dc6d" />

```
sm.qqplot(df["Highly Negative Skew_yeojohnson"], line='45')
plt.show()
```
<img width="792" height="557" alt="image" src="https://github.com/user-attachments/assets/08fe543d-71f9-4d1d-b524-54c1928e7424" />

```
from sklearn.preprocessing import QuantileTransformer

qt = QuantileTransformer(output_distribution='normal', n_quantiles=500)

df["Highly Negative Skew"] = qt.fit_transform(df[["Highly Negative Skew"]])

sm.qqplot(df["Highly Negative Skew"], line='45')
plt.show()
```

<img width="821" height="692" alt="image" src="https://github.com/user-attachments/assets/ee233454-6e7e-4d3c-8462-a7246176a33c" />


# SUMMARY

1. The dataset is loaded using the Pandas library for processing.

2. Ordinal Encoding is used to convert ordered categorical values into numerical values.

3. Label Encoding converts categorical labels into numerical codes.

4. One Hot Encoding creates separate binary columns for each category.

5. Binary Encoding converts categorical values into binary digits to reduce the number of columns.

6. Target Encoding replaces categorical values with numerical values based on the target column.

7. Log, Reciprocal, Square Root and Square Transformations are applied to change the distribution of numerical data.

8. Box-Cox and Yeo-Johnson Transformations are used to reduce skewness in numerical features.

9. Q-Q plots are used to compare the data distribution before and after transformation.

10. Finally, the transformed dataset is saved in CSV format for further use.


# RESULT:
  Thus, the given dataset was successfully read and processed using various Feature Encoding and Transformation techniques. The encoded and transformed data were obtained successfully.
       
