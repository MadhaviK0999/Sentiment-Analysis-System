#To train the model we need to load the dataset andpreprocess the review text before training the model. 
# So we will import the functions from ReviewDatasetLoad and Preprocess files to load the dataset and preprocess the review text respectively.
# import the ReviewDatasetLoad 
from ReviewDatasetLoad import df
# import the prepocess_review function from Preprocess file to preprocess the review text
from Preprocess import preprocess_review
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle
# Apply the preprocess_review function to the 'detailed review' column of the dataframe

df['cleaned_review'] = df['detailed review'].apply(preprocess_review)
#print(df.head())

# map the sentiment labels to numerical values for model training
label_mapping = {'positive': 1,'neutral': 0, 'negative': -1}
df['sentiment_label'] = df['sentiment'].map(label_mapping)
#print(df.head())
#print(df.columns)
# converting the sentences into numbers using countervectorizer
#from sklearn.feature_extraction.text import CountVectorizer 
#the max importantwords we want to consider is 5000 and we want to consider both unigram & bigram feachers for better meaning (example to words rogether "not good"))
vectorizer = CountVectorizer(max_features=5000,ngram_range=(1,3))
#here the fit used to read the data and learn words made word dictionary in alphabetical order and transform it used to convert the wordlist into numbers for machine understanding
x=vectorizer.fit_transform(df['cleaned_review']) 
y=df['sentiment_label']
# Now x is in the form of numbers in the matrix form and y is the target variable which we want to predict using the model.
#Train the model using multinomail is suitable for text data & naive bayes algothirm which is usful for guessing the probability 
# of these reviews being positive, negative or neutral based on the words used in the review.
#from sklearn.naive_bayes import MultinomialNB # importing the mutinomial from sklearn machine learning library
#train the model using fit method
model=MultinomialNB()
# fit method is used to train the model by showing the data from x (number form of reviews) 
# and y(sentiment labels(1 positive,o negative,2 neutral) it stores the pattern and 
# later it uses when new review came to predict the sentiment of that review based on the pattern it learned from the training data.)
model.fit(x,y)
# model is trained now and i am saving the model 
#imported the pickle library to save the model - to save the pythothon objects(trained model and vectorizer) into files 
# later we can use them again without training from the begginning.
with open('sentiment_model.pkl','wb') as model_file: # open a file(sentiment_model.pkl) for write in binary mode to save the model. 
    pickle.dump(model,model_file) # saving trained model into the file model_file.

# same for victorizer object we need to save it in the file because which will be used to convert the new review into numbers 
# before predicting the sentiment.
with open('vectorizer.pkl','wb') as vectorizer_file: # open a file(vectorizer.pkl) for write in binary mode to save the vectorizer.
    pickle.dump(vectorizer,vectorizer_file) # saving trained vectorizer into the file vectorizer_file.

print("Model and vectorizer files saved successfully")