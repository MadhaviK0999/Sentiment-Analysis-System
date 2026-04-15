#First step is to import the libraries 
# import the pandas library to read the csv data file and to perform the data manipulation 
# import the numpy for numerical operations

import pandas as pd
import numpy as np
from textblob import TextBlob

df = pd.read_csv("C:\\Users\\buddh\\Data Science\\Sentiment Analysis System\\Sentiment_Analysis\\customer_reviews.csv")
#print(df.head())

# Renmae the column as Detailed Review
df.rename(columns = {"review":"detailed review"}, inplace=True)
#print(df.head())

#printing unique values of the column 'sentiment'
#print(df['sentiment'].unique())

# dataset contains olny positive and negative reviews. 
# As per the reuirement masking some data as neutral reviews

# randomly converting some reviews to neutral based on the number of records in the dataset
#print(df.shape[0])

#masking 10% of the data as neutral reviews rest is same as original data
#mask = np.random.rand(df.shape[0])<0.1
#df.loc[mask,'sentiment'] = 'neutral'
# As i dont have the neutral sentiment data in the dataset, i tried masking 10% of the data as neutral reviews rest is same as original data but 
# it is not showing proper sentiment for the negative reviews and positive reviews because I have selected as random. 
#To avoid this confusion i am using textblob library to assign the neutral sentiment to the reviews which are having 
# polarity score between -0.2 to 0.2 and rest of the reviews will be assigned as positive and negative.
# based on the text mild and balanced. with the 0.03 threshold is giving more neutral reviews count to reduce this count i have minimised the
#threshold value to 0.03 to -0.03 to get better predictions with thr dataset.


def assign_sentiment(text):
    score = TextBlob(str(text)).sentiment.polarity

    if score > 0.03:
        return "positive"
    elif score < -0.03:
        return "negative"
    else:
        return "neutral"

df["sentiment"] = df["detailed review"].apply(assign_sentiment)

#print(df["sentiment"].value_counts())

#print(df['sentiment'].unique())
