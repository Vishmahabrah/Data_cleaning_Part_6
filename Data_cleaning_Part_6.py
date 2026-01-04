#!/usr/bin/env python
# coding: utf-8

# In[6]:


import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# In[10]:


train=pd.read_csv(r"/Users/pritamkumarsaha/Downloads/Python Datasets/House_price_pred/train.csv")
test=pd.read_csv(r"/Users/pritamkumarsaha/Downloads/Python Datasets/House_price_pred/test.csv")
print("shape of train df = ",train.shape)
print("shape of train df=",test.shape)


# x_train=train.drop(columns = "SalePrice",axis=1)
# y_train=train["SalePrice"]
# x_test=test.copy()
# 
# print(r"shape of x_train df = ",x_train.shape)
# print(r"shape of y_train df =",y_train.shape)
# print(r"shape of x_test df =",x_test.shape)
# 
# 

# **MISSING VALUE IMPUTATION**

# In[13]:


isnull_sum=x_train.isnull().sum()
isnull_sum


# **FIND A NUMERICAL VARIABLE WHICH HAVE MISSING VALUE**

# In[14]:


num_vars=x_train.select_dtypes(include=["int64","float64"]).columns
num_vars_miss=[var for var in num_vars if isnull_sum[var]>0]
num_vars_miss


# **FINDING CATEGORICAL VARIABLES**

# In[15]:


cat_vars = x_train.select_dtypes(include=["O"]).columns
cat_vars_miss = [var for var in cat_vars if isnull_sum[var]>0]
cat_vars_miss


# In[17]:


num_var_mean = ["LotFrontage"]
num_var_median = ["MasVnrArea","GarageYrBlt"]
cat_vars_mode = ['Alley',
 'MasVnrType',
 'BsmtQual',
 'BsmtCond',
 'BsmtExposure',
 'BsmtFinType1',
 'BsmtFinType2',
 'Electrical',
 'FireplaceQu']

cat_vars_missing = ['GarageType',
 'GarageFinish',
 'GarageQual',
 'GarageCond',
 'PoolQC',
 'Fence',
 'MiscFeature']


# **PIPELINE**

# In[19]:


num_var_mean_imputer = Pipeline(steps=[('imputer',SimpleImputer(strategy='mean'))])

num_var_median_imputer = Pipeline(steps=[("imputer",SimpleImputer(strategy='median'))])

cat_vars_mode_imputer = Pipeline(steps=[("imputer",SimpleImputer(strategy="most_frequent"))])

cat_vars_missing_imputer = Pipeline(steps=[("imputer",SimpleImputer(strategy='constant',fill_value="missing"))])


# In[24]:


preprocessor = ColumnTransformer(transformers=[("mean_imputer",num_var_mean_imputer,num_var_mean),("median_imputer",num_var_median_imputer,num_var_median),
                                              ("mode_imputer",cat_vars_mode_imputer,cat_vars_mode),("missing_imputer",cat_vars_missing_imputer,cat_vars_missing)])


# In[25]:


preprocessor.fit(x_train)


# In[26]:


preprocessor.transform


# In[27]:


preprocessor.named_transformers_["mean_imputer"].named_steps["imputer"].statistics_


# In[28]:


train["LotFrontage"].mean()


# In[35]:


x_train_clean=preprocessor.transform(x_test)
x_test_clean=preprocessor.transform(x_test)


# In[36]:


x_train_clean


# In[38]:


preprocessor.transformers_


# In[43]:


x_train_clean_mis_var = pd.DataFrame(x_train_clean,columns = num_var_mean + num_var_median + cat_vars_mode + cat_vars_missing)


# In[45]:


x_train_clean_mis_var


# In[46]:


x_train_clean_mis_var.isnull().sum().sum()


# In[47]:


train['Alley'].value_counts()


# In[50]:


x_train_clean_mis_var['Alley'].value_counts()


# In[52]:


x_train_clean_mis_var['MiscFeature'].value_counts()


# In[ ]:




