import pandas as pd 

df = pd.read_csv('./data/IMDB Dataset.csv')

print('Shape of the dataset: ', df.shape)
print('Columns in the dataset: ', df.columns.tolist())

print('First 5 rows of the dataset: ')
print(df.head())

print(df['sentiment'].value_counts())

print('Missing Values')
print(df.isnull().sum())


print("Sample reviews:")
print(df['review'][0])